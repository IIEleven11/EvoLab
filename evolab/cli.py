"""Command-line interface. Only the ``ui`` command imports Pygame."""

import argparse
import sys
from pathlib import Path

from evolab.envs import ENVIRONMENTS
from evolab.experiment import (
    Experiment,
    ExperimentConfig,
    merge,
    parse_override,
    read_json,
)


def build_config(args) -> ExperimentConfig:
    data = read_json(args.config) if args.config else {}
    if args.environment:
        if data.get("environment", args.environment) != args.environment:
            raise ValueError("the config file is for a different environment")
        data["environment"] = args.environment
    for text in args.set or []:
        data = merge(data, parse_override(text))
    flags = {
        "max_generations": getattr(args, "generations", None),
        "population_size": getattr(args, "population", None),
        "seed": getattr(args, "seed", None),
    }
    ga = {key: value for key, value in flags.items() if value is not None}
    return ExperimentConfig.from_dict(merge(data, {"ga": ga}) if ga else data)


def _format(row: dict) -> str:
    return (
        f"gen {row['generation']:4d}  best {row['best']:9.2f}  mean {row['mean']:9.2f}  "
        f"worst {row['worst']:9.2f}  diversity {row['diversity']:.3f}  "
        f"completion {row['completion_rate']:6.1%}  {row['duration_s']:.3f}s"
    )


def cmd_run(args) -> int:
    from evolab.analytics.plots import plot_history
    from evolab.analytics.storage import default_directory, save_experiment

    config = build_config(args)
    experiment = Experiment(config)
    try:
        experiment.run(None if args.quiet else lambda row: print(_format(row), flush=True))
    except KeyboardInterrupt:
        if not experiment.history:
            raise
        print("\ninterrupted; saving completed generations")
    directory = args.out or default_directory(config.name or config.environment)
    save_experiment(experiment, directory)
    plot_history(experiment.history, Path(directory) / "history.png", config.environment)
    summary = experiment.summary()
    print(f"\nstopped: {summary['stop_reason']}  best fitness: {summary['best_fitness']:.2f}")
    print(f"best agent solves the problem: {summary['best_solves_problem']}")
    for name, value in summary["best_metrics"].items():
        print(f"  {name}: {'-' if value is None else round(value, 3)}")
    for name, result in summary["baselines"].items():
        print(f"  baseline {name}: {result}")
    print(f"saved to {directory}")
    return 0


def cmd_ui(args) -> int:
    from evolab.analytics.storage import load_experiment
    from evolab.ui.app import App

    record = None
    if args.replay:
        record = load_experiment(args.replay)
        config = record.config
    else:
        config = build_config(args)
    App(config, record).run()
    return 0


def cmd_evaluate(args) -> int:
    """Score a saved genome, optionally under different environment parameters."""
    from evolab.analytics.storage import load_experiment
    from evolab.envs import create_environment

    record = load_experiment(args.directory)
    params = record.config.env
    for text in args.set or []:
        override = parse_override(text)
        if set(override) != {"env"}:
            raise ValueError("evaluate only accepts env.* overrides")
        params = merge(params, override["env"])
    env = create_environment(record.config.environment, params)
    count = len(record.snapshots)
    if args.generation is None:
        snapshot = max(record.snapshots, key=lambda s: s.fitness[0])
    elif -count <= args.generation < count:
        snapshot = record.snapshots[args.generation]
    else:
        raise ValueError(f"generation must be below {count}")
    if env.genome.length != snapshot.genomes.shape[1]:
        raise ValueError(
            f"genome length {snapshot.genomes.shape[1]} does not fit this environment "
            f"({env.genome.length})"
        )
    result = env.evaluate(snapshot.genomes[:1])
    print(f"fitness: {result.fitness[0]:.2f}  solved: {bool(result.success[0])}")
    for name, values in result.metrics.items():
        print(f"  {name}: {values[0]:.3f}")
    return 0


def cmd_plot(args) -> int:
    from evolab.analytics.plots import plot_comparison, plot_history
    from evolab.analytics.storage import load_experiment

    records = {Path(d).name: load_experiment(d) for d in args.directories}
    if len(records) == 1:
        name, record = next(iter(records.items()))
        path = plot_history(record.history, args.out, name)
    else:
        path = plot_comparison({n: [r.history] for n, r in records.items()}, args.out)
    print(f"wrote {path}")
    return 0


def cmd_compare(args) -> int:
    from evolab.analytics.compare import compare
    from evolab.analytics.storage import default_directory

    spec = read_json(args.spec)
    if args.generations is not None:
        override = {"ga": {"max_generations": args.generations}}
        spec["base"] = merge(spec.get("base", {}), override)
    directory = args.out or default_directory(spec.get("name", "compare"))
    rows = compare(spec, directory, args.jobs)
    for row in rows:
        first = row["mean_first_success_generation"]
        print(
            f"{row['variant']:<24} best {row['mean_best_fitness']:9.2f} "
            f"± {row['std_best_fitness']:7.2f}  solved {row['solved_runs']}/{row['runs']}  "
            f"first success gen {'-' if first is None else round(first, 1)}  "
            f"completion {row['mean_final_completion_rate']:.1%}"
        )
    print(f"saved to {directory}")
    return 0


def cmd_reproduce(args) -> int:
    from evolab.analytics.storage import reproduce

    differences = reproduce(args.directory)
    if not differences:
        print("reproduced: results are identical")
        return 0
    print(f"{len(differences)} differences, for example:")
    print("\n".join(differences[:10]))
    return 1


def cmd_benchmark(args) -> int:
    from evolab.analytics.benchmark import benchmark

    for name in [args.environment] if args.environment else sorted(ENVIRONMENTS):
        result = benchmark(name, args.generations)
        print(
            f"{name:<8} population {result['population']}  {result['generations']} generations  "
            f"{result['seconds']:.2f}s  {result['evaluations_per_second']:,.0f} evaluations/s  "
            f"{result['ticks_per_second']:,.0f} ticks/s"
        )
    return 0


def _config_arguments(parser) -> None:
    parser.add_argument("environment", nargs="?", choices=sorted(ENVIRONMENTS))
    parser.add_argument("--config", help="experiment JSON file")
    parser.add_argument(
        "--set", action="append", metavar="KEY=VALUE", help="e.g. ga.selection=rank"
    )
    parser.add_argument("--seed", type=int)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evolab", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run an experiment headlessly and save it")
    _config_arguments(run)
    run.add_argument("--generations", type=int)
    run.add_argument("--population", type=int)
    run.add_argument("--out", help="output directory")
    run.add_argument("--quiet", action="store_true")
    run.set_defaults(handler=cmd_run)

    ui = commands.add_parser("ui", help="open the interactive visualisation")
    _config_arguments(ui)
    ui.add_argument("--replay", metavar="DIRECTORY", help="play back a saved experiment")
    ui.set_defaults(handler=cmd_ui)

    evaluate = commands.add_parser("evaluate", help="score a saved genome")
    evaluate.add_argument("directory")
    evaluate.add_argument("--generation", type=int, help="default: the best one")
    evaluate.add_argument("--set", action="append", metavar="env.KEY=VALUE")
    evaluate.set_defaults(handler=cmd_evaluate)

    plot = commands.add_parser("plot", help="chart one or several saved experiments")
    plot.add_argument("directories", nargs="+")
    plot.add_argument("--out", default="plot.png")
    plot.set_defaults(handler=cmd_plot)

    comparison = commands.add_parser("compare", help="compare configurations across seeds")
    comparison.add_argument("spec", help="comparison JSON file")
    comparison.add_argument("--out")
    comparison.add_argument("--generations", type=int)
    comparison.add_argument("--jobs", type=int, default=1, help="parallel processes")
    comparison.set_defaults(handler=cmd_compare)

    again = commands.add_parser("reproduce", help="re-run a saved experiment and verify it")
    again.add_argument("directory")
    again.set_defaults(handler=cmd_reproduce)

    bench = commands.add_parser("benchmark", help="measure headless throughput")
    bench.add_argument("environment", nargs="?", choices=sorted(ENVIRONMENTS))
    bench.add_argument("--generations", type=int, default=10)
    bench.set_defaults(handler=cmd_benchmark)

    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130

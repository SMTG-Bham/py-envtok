"""Run EnvTok stages from a configuration or reopen a selection directory."""

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from envtok import __version__
from envtok.config import AUTO
from envtok.errors import ConfigError, EnvTokError
from envtok.export import write_report
from envtok.molecular import cli as molecular_cli
from envtok.pipeline import Pipeline, load_selection, random_baselines


def _print(data: Any) -> None:
    sys.stdout.write(json.dumps(data, indent=1, default=str) + "\n")


def _support(text: str) -> int | str:
    if text == AUTO:
        return AUTO
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a number or {AUTO!r}, got {text!r}"
        ) from None


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="envtok",
        description="Select whole structures and audit local environment coverage.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("-v", "--verbose", action="store_true", help="log progress")
    commands = parser.add_subparsers(dest="command", required=True)

    def with_config(name: str, text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=text, description=text)
        sub.add_argument(
            "--config", required=True, type=Path, help="YAML configuration"
        )
        return sub

    inspect = with_config(
        "inspect", "check periodic input or prepare a molecular source"
    )
    inspect.add_argument(
        "--sample",
        type=int,
        default=100,
        help="periodic records to inspect (default %(default)s)",
    )
    for stage in molecular_cli.STAGES:
        sub = with_config(stage, f"molecular profile: {stage}")
        if stage == "benchmark":
            sub.add_argument("--seeds", type=int, nargs="+", default=[0])
            sub.add_argument(
                "--fractions",
                type=float,
                nargs="+",
                default=[0.25],
                help="atom ceilings as fractions of training atoms (default 0.25)",
            )
    tokenize = with_config("tokenize", "compute (or resume) the token cache")
    tokenize.add_argument("--shard-index", type=int, default=0)
    tokenize.add_argument("--num-shards", type=int, default=1)
    with_config("index", "merge committed partitions into the global token index")
    for name, text in (
        ("select", "fit classes, select, audit and write the manifest"),
        ("run", "select, audit and export in the configured format"),
    ):
        sub = with_config(name, text)
        sub.add_argument(
            "--min-support",
            type=_support,
            help="override the minimum training-record support (a number, or auto "
            "for periodic input)",
        )
    tune = with_config("tune", "choose the periodic support threshold from the pool")
    budget = tune.add_mutually_exclusive_group()
    budget.add_argument(
        "--atom-budget", type=int, help="most atoms the subset may contain"
    )
    budget.add_argument(
        "--atom-fraction", type=float, help="budget as a fraction of eligible atoms"
    )
    sweep = with_config(
        "sweep", "compare periodic support thresholds using one token cache"
    )
    sweep.add_argument("--min-support", type=int, nargs="+", required=True)

    report = commands.add_parser("report", help="re-run the audit of a selection")
    report.add_argument("--run", required=True, type=Path, help="selection directory")
    export = commands.add_parser("export", help="export the selected structures")
    export_source = export.add_mutually_exclusive_group(required=True)
    export_source.add_argument("--run", type=Path, help="selection directory")
    export_source.add_argument("--config", type=Path, help="molecular configuration")
    export.add_argument("--format", choices=["extxyz", "asedb", "hdf5"], default=None)
    export.add_argument("--output", type=Path, default=None)
    baseline = commands.add_parser(
        "baseline", help="compare coverage under an atom ceiling"
    )
    baseline.add_argument("--run", required=True, type=Path, help="selection directory")
    baseline.add_argument("--seeds", type=int, nargs="+", default=[0])
    return parser


def _dispatch(arguments: argparse.Namespace) -> Any:  # noqa: PLR0911 - one exit per command
    if molecular_cli.supports(arguments):
        return molecular_cli.dispatch(arguments)
    command = arguments.command
    if command == "export" and arguments.config is not None:
        raise ConfigError("export --config requires profile: molecular_v1")
    if command in {"report", "export", "baseline"}:
        if command == "baseline":
            return {"summary": random_baselines(arguments.run, arguments.seeds)}
        pipeline, result = load_selection(arguments.run)
        if command == "report":
            return write_report(result, arguments.run)["classes"]
        fmt = arguments.format or pipeline.config.output.format
        suffix = {"extxyz": ".extxyz", "hdf5": ".h5"}.get(fmt, ".db")
        target = arguments.output or arguments.run / f"subset{suffix}"
        return {"exported": result.export(target, format=fmt)}
    pipeline = Pipeline(arguments.config)
    if command == "inspect":
        return pipeline.inspect(arguments.sample)
    if command == "tokenize":
        return {
            "cache": pipeline.tokenize(
                shard_index=arguments.shard_index, num_shards=arguments.num_shards
            )
        }
    if command == "index":
        return pipeline.index().summary
    if command == "select":
        _, directory = pipeline.select(arguments.min_support)
        return {"selection": directory}
    if command == "run":
        return {"selection": pipeline.run(arguments.min_support)}
    if command == "tune":
        tuning = pipeline.tune(
            atom_budget=arguments.atom_budget, atom_fraction=arguments.atom_fraction
        )
        return {
            **tuning.to_dict()["best"],
            "summary": tuning.write(pipeline.workdir),
        }
    return {"summary": pipeline.sweep(arguments.min_support)}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface.

    Args:
        argv: Arguments (default: ``sys.argv[1:]``).

    Returns:
        Process exit status: 0 on success, 2 for EnvTok errors.
    """
    arguments = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if arguments.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        _print(_dispatch(arguments))
    except EnvTokError as exc:
        sys.stderr.write(f"envtok: error: {exc}\n")
        return 2
    return 0

"""Route molecular profile commands through their independent pipeline."""

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from envtok.errors import ConfigError
from envtok.molecular.pipeline import MolecularPipeline

STAGES = ("ingest", "split", "featurize", "build-targets", "audit", "benchmark")


def is_molecular(path: Path) -> bool:
    """Recognise the molecular profile without changing periodic config parsing."""
    try:
        data = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read configuration: {exc}") from exc
    return isinstance(data, dict) and data.get("profile") == "molecular_v1"


def supports(arguments: argparse.Namespace) -> bool:
    """Check an explicit config or a saved run before dispatching."""
    if arguments.command in STAGES:
        return True
    config = getattr(arguments, "config", None)
    if config is not None:
        return is_molecular(config)
    run = getattr(arguments, "run", None)
    return (
        run is not None
        and (run / "config.resolved.yaml").exists()
        and is_molecular(run / "config.resolved.yaml")
    )


def _export_target(
    arguments: argparse.Namespace, pipeline: MolecularPipeline
) -> Path | None:
    target: Path | None = arguments.output
    if arguments.format not in {None, "extxyz", "hdf5"}:
        raise ConfigError("molecular export supports extxyz and hdf5 only")
    if arguments.format:
        suffix = ".h5" if arguments.format == "hdf5" else ".extxyz"
        target = target or pipeline.directory / f"subset{suffix}"
        if (target.suffix.lower() in {".h5", ".hdf5"}) != (arguments.format == "hdf5"):
            raise ConfigError("output suffix disagrees with requested format")
    return target


def _chosen(pipeline: MolecularPipeline) -> dict[str, int]:
    """The threshold, if this command chose it."""
    if pipeline.tuning is None:
        return {}
    return {"min_source_support": pipeline.tuning.min_source_support}


def dispatch(arguments: argparse.Namespace) -> Any:  # noqa: PLR0911 - stage dispatch
    """Execute one molecular stage and return a concise machine-readable result."""
    command = arguments.command
    config = getattr(arguments, "config", None)
    pipeline = (
        MolecularPipeline.load_run(arguments.run)
        if config is None
        else MolecularPipeline(config)
    )
    min_support = getattr(arguments, "min_support", None)
    if min_support is not None:
        if isinstance(min_support, list):
            raise ConfigError("molecular sweep is not supported; use tune")
        data = pipeline.settings
        data["hierarchy"]["min_source_support"] = min_support
        pipeline = MolecularPipeline(data)
    if command in {"ingest", "split", "inspect"}:
        prepared = pipeline.prepare()
        return {
            "records": prepared["eligible_records"],
            "candidates": prepared["candidate_records"],
            "exclusions": len(prepared["exclusions"]),
            "manifest": pipeline.directory / "ingestion.json",
        }
    if command in {"featurize", "tokenize"}:
        if (
            getattr(arguments, "num_shards", 1) != 1
            or getattr(arguments, "shard_index", 0) != 0
        ):
            raise ConfigError("molecular featurization does not support sharding")
        return {
            "records": len(pipeline.featurize()),
            "features": pipeline.feature_directory,
        }
    if command in {"build-targets", "index"}:
        candidates, mandatory, _, _ = pipeline.build_targets()
        return {
            "candidates": len(candidates),
            "mandatory_targets": len(mandatory),
            "manifest": pipeline.directory / "targets.json",
            **_chosen(pipeline),
        }
    if command == "tune":
        tuning = pipeline.tune(
            atom_budget=arguments.atom_budget, atom_fraction=arguments.atom_fraction
        )
        return {
            **tuning.to_dict()["best"],
            "summary": tuning.write(pipeline.directory.parent),
        }
    if command == "select":
        result = pipeline.select()
        return {
            "selection": pipeline.directory,
            "complete": result.complete,
            "selected_atoms": result.achieved_cost,
            "unmet_constraints": len(result.unmet),
            **_chosen(pipeline),
        }
    if command == "run":
        directory = pipeline.run()
        report = json.loads((directory / "coverage.json").read_text())
        return {
            "selection": directory,
            "complete": report["complete"],
            "selected_atoms": report["achieved_cost"],
            "unmet_constraints": len(report["unmet_constraints"]),
            **_chosen(pipeline),
        }
    if command in {"audit", "report"}:
        return pipeline.audit()
    if command == "export":
        target = _export_target(arguments, pipeline)
        return {"exported": pipeline.export(target)}
    if command in {"benchmark", "baseline"}:
        from envtok.molecular.benchmarks import compare_selectors  # noqa: PLC0415 - optional stage

        summary = compare_selectors(
            pipeline,
            fractions=tuple(getattr(arguments, "fractions", (0.25,))),
            seeds=tuple(arguments.seeds),
        )
        destination = pipeline.directory / "benchmarks.json"
        destination.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        return {"summary": destination}
    raise ConfigError(f"command {command!r} is not supported for molecular_v1")

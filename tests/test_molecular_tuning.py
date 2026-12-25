"""The choice of ``min_source_support`` against every threshold, tried one by one."""

import json
import random
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
import yaml

import envtok.molecular.pipeline as pipeline_module
from envtok.cli import main
from envtok.errors import ConfigError
from envtok.molecular import MolecularPipeline, load_molecular_config
from envtok.molecular.selection import (
    Candidate,
    MolecularSelectionResult,
    build_hierarchy,
    mandatory_targets,
    select_candidates,
)
from envtok.molecular.tuning import SourceSupportTuning, tune_source_support

OMOL = Path(__file__).parents[1] / "examples/molecular/omol/sample.extxyz"
Lineages = dict[str, list[tuple[str, str, str]]]


def random_pool(seed: int) -> tuple[Lineages, dict[str, int]]:
    """Return nested lineages whose fine tokens are common or rare."""
    source = random.Random(seed)  # noqa: S311 - test data
    lineages: Lineages = {}
    for record in range(source.randint(5, 14)):
        atoms = []
        for _ in range(source.randint(1, 5)):
            coarse = source.randrange(3)
            mid = f"{coarse}.{int(4 * source.random() ** 2)}"
            fine = f"{mid}.{int(6 * source.random() ** 2)}"
            atoms.append((f"f{fine}", f"m{mid}", f"c{coarse}"))
        lineages[f"r{record:02d}"] = atoms
    return lineages, {rid: 2 * len(rows) + 1 for rid, rows in lineages.items()}


def core(
    lineages: Lineages, atoms: dict[str, int], threshold: int, **options: Any
) -> tuple[int, frozenset[tuple[str, frozenset[str]]], MolecularSelectionResult]:
    """Fit one threshold independently of the search."""
    hierarchy = build_hierarchy(
        lineages, threshold, rare_policy=options.get("rare_policy", "protect")
    )
    guards = options.get("safeguards", {})
    candidates = [
        Candidate(rid, atoms[rid], hierarchy.targets[rid] | guards.get(rid, set()))
        for rid in lineages
    ]
    mandatory = mandatory_targets(
        candidates, hierarchy, options.get("representatives", 1)
    )
    budget = options.get("atom_budget")
    result = select_candidates(
        candidates,
        mandatory,
        mode="cover" if budget is None else "budget",
        budget=budget,
        prune=options.get("prune", True),
    )
    classes = len(hierarchy.support) - len(hierarchy.optional_targets)
    fitted = frozenset(
        (row.record_id, frozenset(row.targets & mandatory.keys())) for row in candidates
    )
    return classes, fitted, result


def coverage(lineages: Lineages, selected: tuple[str, ...]) -> Fraction:
    """Average share of the lineage of each distinct fine token that is kept."""
    kept = {token for rid in selected for atom in lineages[rid] for token in atom}
    paths = {atom for rows in lineages.values() for atom in rows}
    return Fraction(sum(len(kept & set(path)) for path in paths), 3 * len(paths))


def tried(tuning: SourceSupportTuning) -> list[int]:
    return [trial.min_source_support for trial in tuning.trials]


@pytest.mark.parametrize("policy", ["protect", "optional"])
@pytest.mark.parametrize("seed", range(12))
def test_trials_stop_exactly_where_the_requirements_change(
    seed: int, policy: str
) -> None:
    lineages, atoms = random_pool(seed)
    tuning = tune_source_support(lineages, atoms, rare_policy=policy)
    changes = []
    previous = None
    for threshold in range(1, len(lineages) + 3):
        classes, fitted, result = core(lineages, atoms, threshold, rare_policy=policy)
        if classes and fitted != previous:
            changes.append((threshold, int(result.achieved_cost)))
            previous = fitted
    assert [(t.min_source_support, t.atoms) for t in tuning.trials] == changes
    assert tuning.atoms == sum(atoms.values())
    assert tuning.configurations == len(lineages)


@pytest.mark.parametrize("seed", range(12))
def test_without_a_budget_the_best_balance_of_all_thresholds_wins(seed: int) -> None:
    lineages, atoms = random_pool(seed)
    total = sum(atoms.values())

    def score(threshold: int) -> tuple[Fraction, Fraction]:
        _, _, result = core(lineages, atoms, threshold)
        kept = coverage(lineages, result.selected_ids)
        return kept - Fraction(int(result.achieved_cost), total), kept

    tuning = tune_source_support(lineages, atoms)
    assert tuning.min_source_support == max(range(1, len(lineages) + 3), key=score)
    assert (
        Fraction(tuning.best.tokens, tuning.tokens)
        == score(tuning.best.min_source_support)[1]
    )


@pytest.mark.parametrize("policy", ["protect", "optional"])
@pytest.mark.parametrize("reserve", [0.0, 0.3])
@pytest.mark.parametrize("seed", range(8))
def test_a_budget_gives_the_smallest_threshold_that_fits(
    seed: int, reserve: float, policy: str
) -> None:
    lineages, atoms = random_pool(seed)
    for budget in range(1, sum(atoms.values()) + 1, 3):
        options = {"atom_budget": budget, "rare_policy": policy}
        fitting = []
        for threshold in range(1, len(lineages) + 3):
            classes, _, result = core(lineages, atoms, threshold, **options)
            free = budget * (1 - Fraction(str(reserve)))
            if classes and result.complete and result.achieved_cost <= free:
                fitting.append(threshold)
        if not fitting:
            with pytest.raises(ConfigError, match="no min_source_support meets"):
                tune_source_support(lineages, atoms, reserve=reserve, **options)  # type: ignore[arg-type]
            continue
        tuning = tune_source_support(lineages, atoms, reserve=reserve, **options)  # type: ignore[arg-type]
        assert tuning.min_source_support == fitting[0]
        assert tried(tuning)[-1] == fitting[0]


@pytest.mark.parametrize("seed", range(8))
def test_the_budgeted_core_represents_every_coarser_class(seed: int) -> None:
    lineages, atoms = random_pool(seed)
    budget = sum(atoms.values()) // 2
    best = tune_source_support(lineages, atoms, atom_budget=budget).best
    _, _, result = core(lineages, atoms, best.min_source_support, atom_budget=budget)
    for threshold in range(best.min_source_support, len(lineages) + 3):
        targets = build_hierarchy(lineages, threshold).targets
        kept = set().union(*(targets[rid] for rid in result.selected_ids))
        assert kept == set().union(*targets.values())


def test_unique_fine_tokens_do_not_keep_the_whole_pool() -> None:
    # Scoring the fine tokens alone would tie at zero and keep everything.
    lineages = {f"r{i}": [(f"f{i}", "m", "c")] for i in range(10)}
    tuning = tune_source_support(lineages, dict.fromkeys(lineages, 1))
    assert tried(tuning) == [1, 2, 11]
    assert tuning.min_source_support == 2
    assert (tuning.best.atoms, tuning.best.tokens, tuning.tokens) == (1, 21, 30)


def test_safeguards_representatives_and_pruning_reach_the_trials() -> None:
    lineages, atoms = random_pool(1)
    guards = {"r00": frozenset({"guard"}), "r01": frozenset({"guard"})}
    options: dict[str, Any] = {
        "safeguards": guards,
        "representatives": 2,
        "rare_policy": "optional",
        "prune": False,
    }
    tuning = tune_source_support(lineages, atoms, **options)
    assert len(tuning.trials) > 1
    for trial in tuning.trials:
        _, _, result = core(lineages, atoms, trial.min_source_support, **options)
        assert "guard" in result.target_counts
        assert trial.targets == len(result.target_counts)
        assert trial.unmet == len(result.unmet)
        assert trial.atoms == result.achieved_cost
        assert trial.configurations == len(result.selected_ids)
    # One record cannot represent a class twice.
    assert tuning.trials[0].unmet > 0
    assert tuning.best.unmet == 0


def test_an_impossible_requirement_names_the_closest_threshold() -> None:
    lineages = {"a": [("x", "X")], "b": [("y", "X")], "c": [("z", "Z")]}
    atoms = {"a": 3, "b": 4, "c": 5}
    with pytest.raises(
        ConfigError,
        match=r"meets every requirement; the closest is 2, which misses 1 of 2 "
        r"targets with 12 atoms.*rare_policy: optional",
    ):
        tune_source_support(lineages, atoms, representatives=2)
    with pytest.raises(ConfigError, match="within 6 atoms; the closest is 2"):
        tune_source_support(lineages, atoms, atom_budget=6)


def test_the_summary_names_the_rule(tmp_path: Path) -> None:
    lineages, atoms = random_pool(3)
    tuning = tune_source_support(lineages, atoms)
    summary = json.loads(tuning.write(tmp_path / "new").read_text())
    assert summary == tuning.to_dict()
    assert summary["rule"] == "balance"
    assert summary["best"] in summary["trials"]
    assert summary["trials"][0]["token_coverage"] == 1
    budgeted = tune_source_support(
        lineages, atoms, atom_budget=tuning.atoms, reserve=0.1
    )
    assert budgeted.to_dict()["rule"] == "atom_budget"
    assert budgeted.to_dict()["background_reserve_fraction"] == 0.1


@pytest.fixture
def omol(tmp_path: Path) -> dict[str, Any]:
    """The bundled OMol25 sample: 29 configurations with 650 atoms."""
    return {
        "profile": "molecular_v1",
        "source": {"path": str(OMOL), "label_namespace": "test"},
        "geometry": {"backend": "radial"},
        "hierarchy": {"min_source_support": "auto"},
        "selection": {"mode": "budget", "atom_fraction": 0.25},
        "execution": {"workdir": str(tmp_path / "runs")},
        "output": {"format": "none"},
    }


@pytest.mark.parametrize(
    "selection",
    [
        {"mode": "budget", "atom_fraction": 0.25},
        {"mode": "budget", "atom_budget": 300, "background_reserve_fraction": 0.2},
        {"mode": "cover"},
    ],
)
def test_an_automatic_run_matches_a_run_with_the_chosen_number(
    omol: dict[str, Any], selection: dict[str, Any]
) -> None:
    omol["selection"] = selection
    automatic = MolecularPipeline(omol)
    result = automatic.select()
    tuning = automatic.tuning
    assert tuning is not None
    assert result.complete
    core = [rid for rid, why in result.reasons.items() if why == "chemical_core"]
    rows = automatic.ingest().candidates
    assert sum(r.natoms for r in rows if r.record_id in core) == tuning.best.atoms
    assert len(core) == tuning.best.configurations
    assert len(result.target_counts) == tuning.best.targets
    summary = automatic.directory / "support_tuning.json"
    assert json.loads(summary.read_text()) == tuning.to_dict()

    omol["hierarchy"] = {"min_source_support": tuning.min_source_support}
    fixed = MolecularPipeline(omol)
    assert fixed.select() == result
    assert fixed.tuning is None
    assert not (fixed.directory / "support_tuning.json").exists()


def test_a_reopened_automatic_run_keeps_its_targets(
    omol: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    pipeline = MolecularPipeline(omol)
    result = pipeline.select()
    monkeypatch.setattr(pipeline_module, "tune_source_support", None)
    saved = MolecularPipeline.load_run(pipeline.directory)
    assert saved.settings["hierarchy"]["min_source_support"] == "auto"
    assert saved.select().selected_ids == result.selected_ids
    assert saved.audit()["complete"]


def test_tune_can_replace_the_configured_budget(omol: dict[str, Any]) -> None:
    pipeline = MolecularPipeline(omol)
    assert pipeline.tune().atom_budget == 162
    assert pipeline.tune(atom_fraction=0.5).atom_budget == 325
    assert pipeline.tune(atom_budget=650).min_source_support == 1
    with pytest.raises(ConfigError, match="not both"):
        pipeline.tune(atom_budget=100, atom_fraction=0.5)
    with pytest.raises(ConfigError, match="positive integer"):
        pipeline.tune(atom_budget=0)
    omol["selection"] = {"mode": "cover"}
    omol["hierarchy"] = {"min_source_support": 7}
    cover = MolecularPipeline(omol)
    assert cover.tune().atom_budget is None
    assert cover.tune(atom_budget=100).atom_budget == 100


def test_only_auto_is_accepted_as_text(omol: dict[str, Any]) -> None:
    load_molecular_config(omol)
    for value in ("Auto", "20", "", None, 0):
        omol["hierarchy"] = {"min_source_support": value}
        with pytest.raises(ConfigError, match="min_source_support must be"):
            load_molecular_config(omol)


def test_command_line(
    omol: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    omol["hierarchy"] = {"min_source_support": 5}
    path = tmp_path / "omol.yaml"
    path.write_text(yaml.safe_dump(omol))

    def call(*arguments: str) -> dict[str, Any]:
        assert main([arguments[0], "--config", str(path), *arguments[1:]]) == 0
        output: dict[str, Any] = json.loads(capsys.readouterr().out)
        return output

    tuned = call("tune")
    assert tuned["min_source_support"] == 2
    assert tuned["core_atoms"] == 48
    assert Path(tuned["summary"]) == tmp_path / "runs" / "support_tuning.json"
    assert call("tune", "--atom-budget", "650")["min_source_support"] == 1
    for command in ("select", "run"):
        assert call(command, "--min-support", "auto")["min_source_support"] == 2
        assert "min_source_support" not in call(command)
    omol["hierarchy"] = {"min_source_support": "auto"}
    path.write_text(yaml.safe_dump(omol))
    assert call("build-targets")["min_source_support"] == 2
    assert main(["tune", "--config", str(path), "--atom-budget", "30"]) == 2
    assert "within 30 atoms; the closest is 2" in capsys.readouterr().err

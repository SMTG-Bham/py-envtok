"""Automatic choice of the support threshold: completeness, rules and settings."""

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from helpers import CORPUS, random_pool

import envtok
from envtok.coarsen import CoverageBuilder, Pool
from envtok.corpus import Corpus
from envtok.errors import ConfigError
from envtok.selection import Selector
from envtok.store.cache import TokenCache
from envtok.tokenization import Tokenizer
from envtok.tuning import SupportTuning, pick_by_loss, tune_pools, tune_support


def tune(pool: Pool, selector: Selector | None = None, **settings: Any) -> Any:
    return tune_pools(
        pool, [(pool, selector or Selector())], CoverageBuilder(), **settings
    )


def outcome(pool: Pool, threshold: int, selector: Selector) -> tuple[int, int]:
    """Atoms and distinct tokens of a selection, without the tuning code."""
    classes = CoverageBuilder(min_structure_support=threshold).fit_pool(pool)
    result = selector.select(classes)
    rows = {item.record_index for item in result.selected}
    tokens = {
        token
        for record, token in zip(
            pool.edge_record.tolist(), pool.edge_token.tolist(), strict=True
        )
        if record in rows
    }
    return result.natoms, len(tokens)


@pytest.mark.parametrize("prune_after_repair", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_no_threshold_beats_the_chosen_one(seed: int, prune_after_repair: bool) -> None:
    pool = random_pool(seed, n_records=25)
    selector = Selector(prune_after_repair=prune_after_repair)
    # Every threshold is tried here, not only those where the classes change.
    outcomes = {
        t: outcome(pool, t, selector) for t in range(2, len(pool.record_ids) + 3)
    }
    tuning = tune(pool, selector)
    trials = {t.min_structure_support: (t.atoms, t.full_tokens) for t in tuning.trials}
    assert trials.items() <= outcomes.items()
    assert set(trials.values()) == set(outcomes.values())
    total_atoms, total_tokens = int(pool.natoms.sum()), len(pool.token_ids)

    def balance(value: tuple[int, int]) -> int:
        return value[1] * total_atoms - value[0] * total_tokens

    best = trials[tuning.min_structure_support]
    assert balance(best) == max(map(balance, outcomes.values()))
    for budget in sorted({atoms for atoms, _ in outcomes.values()}):
        chosen = tune(pool, selector, atom_budget=budget).best
        within = [(d, -a) for a, d in outcomes.values() if a <= budget]
        assert (chosen.full_tokens, -chosen.atoms) == max(within)


def test_ties_keep_the_finest_classes() -> None:
    pool = random_pool(0, n_records=25)
    tuning = tune(pool)
    best = tuning.best
    assert best.same_subset_as is None
    repeats = [t for t in tuning.trials if t.same_subset_as is not None]
    assert repeats
    by_threshold = {t.min_structure_support: t for t in tuning.trials}
    for trial in repeats:
        original = by_threshold[trial.same_subset_as]
        assert original.same_subset_as is None
        assert original.min_structure_support < trial.min_structure_support
        assert (original.atoms, original.full_tokens) == (
            trial.atoms,
            trial.full_tokens,
        )


def test_a_step_skips_thresholds_and_says_so() -> None:
    pool = random_pool(1, n_records=60)
    full, coarse = tune(pool), tune(pool, step=0.5)
    thresholds = [t.min_structure_support for t in coarse.trials]
    assert len(thresholds) < len(full.trials)
    assert all(b >= 1.5 * a for a, b in itertools.pairwise(thresholds))
    assert full.to_dict()["every_threshold_covered"]
    assert not coarse.to_dict()["every_threshold_covered"]


def test_strata_share_one_threshold() -> None:
    pool = random_pool(2, n_records=40)

    def part(rows: np.ndarray) -> Pool:
        keep = np.isin(pool.edge_record, rows)
        used, tokens = np.unique(pool.edge_token[keep], return_inverse=True)
        return Pool(
            record_ids=pool.record_ids[rows],
            natoms=pool.natoms[rows],
            native_ids=[pool.native_ids[r] for r in rows],
            edge_record=np.searchsorted(rows, pool.edge_record[keep]),
            edge_token=tokens,
            edge_multiplicity=pool.edge_multiplicity[keep],
            token_ids=np.arange(used.size),
            token_keys=[pool.token_keys[t] for t in used],
        )

    strata = [part(np.arange(0, 40, 2)), part(np.arange(1, 40, 2))]
    selector = Selector()
    tuning = tune_pools(pool, [(p, selector) for p in strata], CoverageBuilder())
    atoms = {
        t: sum(outcome(p, t, selector)[0] for p in strata)
        for t in range(2, len(pool.record_ids) + 3)
    }
    trials = {t.min_structure_support: t.atoms for t in tuning.trials}
    assert trials.items() <= atoms.items()
    assert set(trials.values()) == set(atoms.values())
    changes = {
        t.min_structure_support for p in strata for t in tune(p, selector).trials
    }
    assert set(trials) == changes


def test_an_atom_fraction_rounds_down() -> None:
    pool = random_pool(0)
    total = int(pool.natoms.sum())
    tuning = tune(pool, atom_fraction=0.999)
    assert tuning.atom_budget == total * 999 // 1000
    assert tune(pool, atom_fraction=1).atom_budget == total


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        ({"atom_budget": 1}, r"within 1 atoms; the smallest has \d+ atoms, at T="),
        ({"atom_budget": 0}, "atom_budget must be a positive integer"),
        ({"atom_budget": 2.5}, "atom_budget must be a positive integer"),
        ({"atom_budget": 9, "atom_fraction": 0.5}, "not both"),
        ({"atom_fraction": 0}, "atom_fraction must be above 0"),
        ({"atom_fraction": 1.5}, "atom_fraction must be above 0"),
        ({"atom_fraction": "half"}, "atom_fraction must be above 0"),
        ({"step": -0.1}, "support_step"),
        ({"step": float("inf")}, "support_step"),
        ({"step": True}, "support_step"),
    ],
)
def test_invalid_settings(settings: dict[str, Any], match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        tune(random_pool(0), **settings)


@pytest.fixture(scope="module")
def cache(tmp_path_factory: pytest.TempPathFactory) -> TokenCache:
    corpus = Corpus.from_extxyz(CORPUS, dataset="fx", revision="v1", split="train")
    workdir = tmp_path_factory.getbasetemp() / "envtok-shared-full"
    return Tokenizer().run(corpus, workdir, batch_size=5)


def test_cache_tuning_matches_the_independent_audit(
    cache: TokenCache, tmp_path: Path
) -> None:
    tuning = envtok.tune_support(cache)
    assert isinstance(tuning, SupportTuning)
    saved = json.loads(tuning.write(tmp_path / "new").read_text())
    assert saved["rule"] == "balance"
    assert saved["best"]["min_structure_support"] == tuning.min_structure_support
    for row in saved["trials"]:
        classes = CoverageBuilder(
            min_structure_support=row["min_structure_support"]
        ).fit(cache)
        report = Selector().select(classes).validate()
        assert row["classes"] == report["classes"]["required"]
        assert row["selected_structures"] == report["structures"]["selected"]
        assert row["selected_atoms"] == report["atoms"]["selected"]
        assert row["atom_retention"] == report["atoms"]["retention"]
        assert row["full_token_coverage"] == report["full_tokens"]["fraction"]
    limited = tune_support(cache, CoverageBuilder(), Selector(), atom_budget=60)
    assert limited.to_dict()["rule"] == "atom_budget"
    assert limited.best.atoms <= 60
    with pytest.raises(ConfigError, match="no eligible 'test' records"):
        tune_support(cache, split="test")


class TestPickByLoss:
    def test_the_lowest_loss_wins_when_nothing_is_favoured(self) -> None:
        losses = {2: 0.4, 5: 0.3, 9: 0.5}
        assert pick_by_loss(losses, losses, 100) == 5

    def test_a_proposal_wins_unless_the_evidence_is_clear(self) -> None:
        losses = dict.fromkeys(range(2, 102), 0.5) | {7: 0.45}
        assert pick_by_loss(losses, [100], 20) == 100
        assert pick_by_loss(losses, [100], 20_000) == 7

    def test_ties_go_to_the_lowest_threshold(self) -> None:
        assert pick_by_loss({9: 0.2, 3: 0.2}, [3, 9], 5) == 3

    @pytest.mark.parametrize(
        ("losses", "proposals", "groups", "delta", "match"),
        [
            ({2: 0.1}, [], 5, 0.05, "proposals"),
            ({2: 0.1}, [3], 5, 0.05, "proposals"),
            ({2: 1.1}, [2], 5, 0.05, "losses"),
            ({2: float("nan")}, [2], 5, 0.05, "losses"),
            ({2: 0.1}, [2], 0, 0.05, "groups"),
            ({2: 0.1}, [2], 5, 1.0, "delta"),
        ],
    )
    def test_invalid_arguments(
        self,
        losses: dict[int, float],
        proposals: list[int],
        groups: int,
        delta: float,
        match: str,
    ) -> None:
        with pytest.raises(ConfigError, match=match):
            pick_by_loss(losses, proposals, groups, delta=delta)

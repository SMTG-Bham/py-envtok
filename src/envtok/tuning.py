"""Choose the structure-support threshold T for a dataset.

Raising T changes the classes only once it passes the smallest support of a class
formed on the ladder. Jumping from one such point to the next tries every
selection that some T gives, so the best trial is the best of all thresholds.

Few atoms and much detail pull in opposite directions. The cheapest subset keeps
the least detail, so the atom count alone cannot choose T. Two rules weigh them:

* With an atom budget, take the trial that keeps the most distinct full tokens
  within it.
* Without one, take the trial with the largest ``full_token_coverage -
  atom_retention``. This trades one percent of the tokens for one percent of the
  atoms. It usually gives T=2, because coarser classes lose tokens faster than they
  save atoms. It is a convention, not an estimate of model error.

Neither choice can be beaten in both atoms and detail. To choose by the error of a
trained model instead, see :func:`pick_by_loss`. The theorems are in
``EnvTok/Tuning`` of https://github.com/LouieSlocombe/py-envtok-lean.
"""

import hashlib
import json
import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from envtok._arrays import sorted_unique
from envtok.coarsen import CoverageBuilder, Pool
from envtok.errors import ConfigError
from envtok.records import Split
from envtok.selection import Selector
from envtok.store.cache import TokenCache

LOGGER = logging.getLogger("envtok")
TUNING_FILE = "support_tuning.json"


@dataclass(frozen=True, slots=True)
class SupportTrial:
    """The selection at one threshold.

    Attributes:
        min_structure_support: Threshold T.
        classes: Required classes, summed over protected strata.
        structures: Selected structures.
        atoms: Selected atoms.
        full_tokens: Distinct full tokens in the subset.
        same_subset_as: Lowest threshold that selected the same structures, if
            it is not this one.
    """

    min_structure_support: int
    classes: int
    structures: int
    atoms: int
    full_tokens: int
    same_subset_as: int | None = None


@dataclass(frozen=True, slots=True)
class SupportTuning:
    """Every trial and the threshold chosen from them.

    Attributes:
        best: The chosen trial.
        trials: All trials, by increasing threshold.
        structures: Eligible structures.
        atoms: Eligible atoms.
        full_tokens: Distinct full tokens of the eligible pool.
        atom_budget: The atom budget, or ``None`` for the balance rule.
        step: Smallest relative increase between trials. At zero the trials
            contain every selection that a threshold can give.
    """

    best: SupportTrial
    trials: tuple[SupportTrial, ...]
    structures: int
    atoms: int
    full_tokens: int
    atom_budget: int | None
    step: float

    @property
    def min_structure_support(self) -> int:
        """The chosen threshold T."""
        return self.best.min_structure_support

    def to_dict(self) -> dict[str, Any]:
        """Return the content of ``support_tuning.json``."""

        def row(trial: SupportTrial) -> dict[str, Any]:
            return {
                "min_structure_support": trial.min_structure_support,
                "classes": trial.classes,
                "selected_structures": trial.structures,
                "selected_atoms": trial.atoms,
                "atom_retention": trial.atoms / self.atoms,
                "full_token_coverage": trial.full_tokens / self.full_tokens,
                "same_subset_as": trial.same_subset_as,
            }

        return {
            "rule": "balance" if self.atom_budget is None else "atom_budget",
            "atom_budget": self.atom_budget,
            "support_step": self.step,
            "every_threshold_covered": self.step == 0,
            "eligible": {
                "structures": self.structures,
                "atoms": self.atoms,
                "full_tokens": self.full_tokens,
            },
            "best": row(self.best),
            "trials": [row(trial) for trial in self.trials],
        }

    def write(self, directory: str | Path) -> Path:
        """Write ``support_tuning.json`` and return its path."""
        return write_tuning(self.to_dict(), directory)


def write_tuning(data: Mapping[str, Any], directory: str | Path) -> Path:
    """Write ``support_tuning.json`` and return its path."""
    path = Path(directory) / TUNING_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n")
    return path


def tune_support(
    cache: TokenCache,
    builder: CoverageBuilder | None = None,
    selector: Selector | None = None,
    *,
    split: Split | str = Split.TRAIN,
    atom_budget: int | None = None,
    atom_fraction: float | None = None,
    step: float = 0.0,
) -> SupportTuning:
    """Choose T for the eligible pool of a token cache.

    Args:
        cache: Indexed token cache.
        builder: Class builder. Its own threshold is ignored.
        selector: Selector used at every threshold.
        split: Fit split.
        atom_budget: Most atoms the subset may contain.
        atom_fraction: The budget as a fraction of the eligible atoms.
        step: Smallest relative increase between trials. Zero tries every
            threshold that matters. 0.1 suits pools too large for that.

    Returns:
        The trials and the chosen threshold.

    Raises:
        ConfigError: If a setting is invalid or no threshold fits the budget.
    """
    builder = builder or CoverageBuilder()
    pool = builder.load_pool(cache, split)
    return tune_pools(
        pool,
        [(pool, selector or Selector())],
        builder,
        atom_budget=atom_budget,
        atom_fraction=atom_fraction,
        step=step,
    )


def tune_pools(
    pool: Pool,
    parts: Sequence[tuple[Pool, Selector]],
    builder: CoverageBuilder,
    *,
    atom_budget: int | None = None,
    atom_fraction: float | None = None,
    step: float = 0.0,
) -> SupportTuning:
    """Choose one T for a pool that is selected in parts.

    Args:
        pool: The whole eligible pool.
        parts: Pool and selector of every protected stratum, or of the whole
            pool.
        builder: Class builder. Its own threshold is ignored.
        atom_budget: See :func:`tune_support`.
        atom_fraction: See :func:`tune_support`.
        step: See :func:`tune_support`.

    Returns:
        The trials and the chosen threshold.
    """
    check_settings(atom_budget, atom_fraction, step)
    pool_atoms = int(pool.natoms.sum())
    if atom_fraction is not None:
        atom_budget = math.floor(Fraction(str(atom_fraction)) * pool_atoms)
    trials = _sweep(pool, parts, builder, step)
    return SupportTuning(
        best=_best(trials, pool_atoms, len(pool.token_ids), atom_budget),
        trials=tuple(trials),
        structures=len(pool.record_ids),
        atoms=pool_atoms,
        full_tokens=len(pool.token_ids),
        atom_budget=atom_budget,
        step=step,
    )


def check_settings(
    atom_budget: int | None, atom_fraction: float | None, step: float
) -> None:
    """Raise ``ConfigError`` for invalid tuning settings."""
    if atom_budget is not None and atom_fraction is not None:
        raise ConfigError("set atom_budget or atom_fraction, not both")
    if atom_budget is not None and (type(atom_budget) is not int or atom_budget < 1):
        raise ConfigError("atom_budget must be a positive integer")
    if atom_fraction is not None and not (
        type(atom_fraction) in {int, float} and 0 < atom_fraction <= 1
    ):
        raise ConfigError("atom_fraction must be above 0 and at most 1")
    if not (type(step) in {int, float} and 0 <= step < math.inf):
        raise ConfigError("support_step must be a finite number of at least 0")


def _sweep(
    pool: Pool,
    parts: Sequence[tuple[Pool, Selector]],
    builder: CoverageBuilder,
    step: float,
) -> list[SupportTrial]:
    """Select at every threshold where the classes of some part change."""
    prepared = [
        (
            part,
            selector,
            builder.vocabulary(part),
            np.searchsorted(pool.record_ids, part.record_ids),
        )
        for part, selector in parts
    ]
    trials: list[SupportTrial] = []
    first: dict[bytes, int] = {}
    threshold: int | None = builder.profile.min_support
    while threshold is not None:
        fitted = builder.with_threshold(threshold)
        chosen = np.zeros(len(pool.record_ids), dtype=bool)
        n_classes = 0
        following = []
        for part, selector, vocabulary, position in prepared:
            classes = fitted.fit_pool(part, vocabulary=vocabulary)
            selected = selector.select(classes).selected
            chosen[position[[item.record_index for item in selected]]] = True
            n_classes += classes.n_classes
            if classes.next_threshold is not None:
                following.append(classes.next_threshold)
        subset = hashlib.sha256(np.packbits(chosen).tobytes()).digest()
        earlier = first.setdefault(subset, threshold)
        trial = SupportTrial(
            min_structure_support=threshold,
            classes=n_classes,
            structures=int(chosen.sum()),
            atoms=int(pool.natoms[chosen].sum()),
            full_tokens=sorted_unique(pool.edge_token[chosen[pool.edge_record]]).size,
            same_subset_as=None if earlier == threshold else earlier,
        )
        LOGGER.info(
            "T=%d keeps %d atoms and %d full tokens",
            trial.min_structure_support,
            trial.atoms,
            trial.full_tokens,
        )
        trials.append(trial)
        threshold = (
            max(min(following), math.ceil(threshold * (1 + step)))
            if following
            else None
        )
    return trials


def _best(
    trials: Sequence[SupportTrial],
    pool_atoms: int,
    pool_tokens: int,
    atom_budget: int | None,
) -> SupportTrial:
    """Apply the rule of the module docstring. Ties go to the lowest threshold."""
    if atom_budget is None:
        # Integers compare the difference of the two fractions exactly.
        return max(
            trials,
            key=lambda t: (
                t.full_tokens * pool_atoms - t.atoms * pool_tokens,
                t.full_tokens,
            ),
        )
    affordable = [trial for trial in trials if trial.atoms <= atom_budget]
    if not affordable:
        least = min(trials, key=lambda t: t.atoms)
        raise ConfigError(
            f"no support threshold gives a subset within {atom_budget} atoms; the "
            f"smallest has {least.atoms} atoms, at T={least.min_structure_support}"
        )
    return max(affordable, key=lambda t: (t.full_tokens, -t.atoms))


def pick_by_loss(
    losses: Mapping[int, float],
    proposals: Iterable[int],
    groups: int,
    *,
    delta: float = 0.05,
) -> int:
    """Choose T by the held-out loss of models trained on the subsets.

    Fix the proposals before looking at any loss, for example the threshold of
    :func:`tune_support` and the default of 100. With probability ``1 - delta``
    the result is nearly as good as the best proposal and as the best trial. The
    margins shrink with the number of groups.

    Args:
        losses: Mean development loss of each distinct subset, scaled to lie
            between 0 and 1, by threshold.
        proposals: Thresholds suggested in advance, all of them in ``losses``.
        groups: Independent development groups. Frames of one parent structure
            count as one group, and none may be used for selection or training.
        delta: Accepted probability of missing the margins.

    Returns:
        The chosen threshold.

    Raises:
        ConfigError: If an argument is outside its range.
    """
    favoured = set(proposals)
    if not favoured or not favoured <= losses.keys():
        raise ConfigError("proposals must name at least one threshold of losses")
    if not all(0 <= loss <= 1 for loss in losses.values()):
        raise ConfigError("losses must lie between 0 and 1")
    if groups < 1 or not 0 < delta < 1:
        raise ConfigError("groups must be positive and delta between 0 and 1")

    def bound(threshold: int) -> float:
        weight = 1 / (2 * len(losses))
        if threshold in favoured:
            weight += 1 / (2 * len(favoured))
        return losses[threshold] + math.sqrt(
            math.log(1 / (weight * delta)) / (2 * groups)
        )

    return min(sorted(losses), key=bound)

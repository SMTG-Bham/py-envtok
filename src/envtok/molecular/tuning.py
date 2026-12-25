"""Choose ``hierarchy.min_source_support`` for a pool of molecules.

A token counts towards every coarser token of its lineage, so raising the
threshold only merges classes. It changes one only after passing its number of
witnesses. Jumping from one such point to the next tries every chemical core that
some threshold gives. Geometry refinement starts after the core is complete, so
the trials leave it out. Two rules choose among them:

* With an atom budget, take the smallest threshold whose core meets every
  requirement within it. With ``rare_policy: protect`` that core also represents
  every class of any higher threshold, so no other choice guarantees more.
* Without one, take the largest ``token_coverage - atom_retention``. Token
  coverage averages over the token resolutions, because fine tokens are often
  unique to one atom. Counting only those would score every threshold alike. This
  rule is a convention, not an estimate of model error.

The theorems are in ``EnvTok/Tuning/Molecular.lean`` of
https://github.com/LouieSlocombe/py-envtok-lean.
"""

import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from envtok.errors import ConfigError
from envtok.molecular.selection import (
    Candidate,
    HierarchyResult,
    build_hierarchy,
    mandatory_targets,
    select_candidates,
)
from envtok.tuning import write_tuning

LOGGER = logging.getLogger("envtok")


@dataclass(frozen=True, slots=True)
class SourceSupportTrial:
    """The chemical core at one threshold.

    Attributes:
        min_source_support: The threshold.
        targets: Mandatory targets.
        unmet: Mandatory targets that the core misses.
        configurations: Configurations in the core.
        atoms: Atoms in the core.
        tokens: Pairs of a distinct fine token and a resolution of its lineage
            that occur in the core.
    """

    min_source_support: int
    targets: int
    unmet: int
    configurations: int
    atoms: int
    tokens: int


@dataclass(frozen=True, slots=True)
class SourceSupportTuning:
    """The trials and the threshold chosen from them.

    Attributes:
        best: The chosen trial.
        trials: The trials by increasing threshold. With a budget they end at
            the first one that fits.
        configurations: Candidate configurations.
        atoms: Candidate atoms.
        tokens: Pairs of a distinct fine token and a resolution in the pool.
        atom_budget: The atom budget, or ``None`` for the balance rule.
        reserve: Fraction of the budget kept free for the background.
    """

    best: SourceSupportTrial
    trials: tuple[SourceSupportTrial, ...]
    configurations: int
    atoms: int
    tokens: int
    atom_budget: int | None
    reserve: float

    @property
    def min_source_support(self) -> int:
        """The chosen threshold."""
        return self.best.min_source_support

    def to_dict(self) -> dict[str, Any]:
        """Return the content of ``support_tuning.json``."""

        def row(trial: SourceSupportTrial) -> dict[str, Any]:
            return {
                "min_source_support": trial.min_source_support,
                "mandatory_targets": trial.targets,
                "unmet_targets": trial.unmet,
                "core_configurations": trial.configurations,
                "core_atoms": trial.atoms,
                "atom_retention": trial.atoms / self.atoms,
                "token_coverage": trial.tokens / self.tokens,
            }

        return {
            "rule": "balance" if self.atom_budget is None else "atom_budget",
            "atom_budget": self.atom_budget,
            "background_reserve_fraction": self.reserve,
            "candidates": {
                "configurations": self.configurations,
                "atoms": self.atoms,
            },
            "best": row(self.best),
            "trials": [row(trial) for trial in self.trials],
        }

    def write(self, directory: str | Path) -> Path:
        """Write ``support_tuning.json`` and return its path."""
        return write_tuning(self.to_dict(), directory)


def tune_source_support(
    lineages: Mapping[str, Sequence[Sequence[str]]],
    atoms: Mapping[str, int],
    *,
    safeguards: Mapping[str, frozenset[str]] | None = None,
    representatives: int = 1,
    rare_policy: str = "protect",
    atom_budget: int | None = None,
    reserve: float = 0.0,
    prune: bool = True,
) -> SourceSupportTuning:
    """Choose ``min_source_support`` from the chemical cores it can give.

    Args:
        lineages: Fine-to-coarse tokens of every atom, by record ID.
        atoms: Atom count of every record.
        safeguards: Mandatory targets that do not depend on the threshold.
        representatives: Selected configurations needed per mandatory target.
        rare_policy: ``protect`` or ``optional``, as in ``build_hierarchy``.
        atom_budget: Hard atom limit of the selection.
        reserve: Fraction of the budget that the core must leave free.
        prune: Whether the selection prunes its core.

    Returns:
        The trials and the chosen threshold.

    Raises:
        ConfigError: If no threshold gives a complete core within the budget.
    """
    weights = Counter(
        token
        for path in {tuple(atom) for rows in lineages.values() for atom in rows}
        for token in path
    )
    limit = None if atom_budget is None else atom_budget * (1 - Fraction(str(reserve)))
    trials: list[SourceSupportTrial] = []
    fitting: list[SourceSupportTrial] = []
    threshold: int | None = 1
    while threshold is not None:
        hierarchy = build_hierarchy(lineages, threshold, rare_policy=rare_policy)
        if len(hierarchy.optional_targets) == len(hierarchy.support):
            break  # Nothing would be required from here on.
        candidates = [
            Candidate(rid, atoms[rid], targets | (safeguards or {}).get(rid, set()))
            for rid, targets in hierarchy.targets.items()
        ]
        mandatory = mandatory_targets(candidates, hierarchy, representatives)
        core = select_candidates(
            candidates,
            mandatory,
            mode="cover" if atom_budget is None else "budget",
            budget=atom_budget,
            prune=prune,
        )
        seen: set[str] = set()
        for rid in core.selected_ids:
            seen.update(*lineages[rid])
        trial = SourceSupportTrial(
            min_source_support=threshold,
            targets=len(mandatory),
            unmet=len(core.unmet),
            configurations=len(core.selected_ids),
            atoms=int(core.achieved_cost),
            tokens=sum(weights[token] for token in seen),
        )
        LOGGER.info(
            "min_source_support=%d needs %d atoms for %d targets and misses %d",
            trial.min_source_support,
            trial.atoms,
            trial.targets,
            trial.unmet,
        )
        trials.append(trial)
        if core.complete and (limit is None or trial.atoms <= limit):
            fitting.append(trial)
            if limit is not None:
                break
        threshold = _next_support(hierarchy, rare_policy)
    pool_atoms = sum(atoms[rid] for rid in lineages)
    pool_tokens = weights.total()
    if not fitting:
        raise _nothing_fits(trials, limit)
    return SourceSupportTuning(
        # Integers compare the difference of the two fractions exactly. Ties go to
        # the most tokens, then to the lowest threshold.
        best=max(
            fitting,
            key=lambda t: (t.tokens * pool_atoms - t.atoms * pool_tokens, t.tokens),
        ),
        trials=tuple(trials),
        configurations=len(lineages),
        atoms=pool_atoms,
        tokens=pool_tokens,
        atom_budget=atom_budget,
        reserve=reserve,
    )


def _next_support(hierarchy: HierarchyResult, rare_policy: str) -> int | None:
    """Lowest higher threshold that changes a class or a requirement.

    The coarsest token of a lineage stays its class at any higher threshold.
    With optional rare classes, a class stops being mandatory once the threshold
    passes the number of records assigned to it.
    """
    counts = {
        hierarchy.source_support[token]
        for fine, token in hierarchy.mapping.items()
        if token != hierarchy.lineage[fine][-1]
    }
    if rare_policy == "optional":
        counts.update(
            count
            for token, count in hierarchy.support.items()
            if token not in hierarchy.optional_targets
        )
    return min(counts) + 1 if counts else None


def _nothing_fits(
    trials: Sequence[SourceSupportTrial], limit: Fraction | None
) -> ConfigError:
    closest = min(trials, key=lambda t: (t.unmet, t.atoms))
    within = "" if limit is None else f" within {int(limit)} atoms"
    return ConfigError(
        f"no min_source_support meets every requirement{within}; the closest is "
        f"{closest.min_source_support}, which misses {closest.unmet} of "
        f"{closest.targets} targets with {closest.atoms} atoms. Raise the budget, "
        "lower min_selected_representatives or set rare_policy: optional"
    )

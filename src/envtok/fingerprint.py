"""Hash canonical stage inputs to identify reusable periodic caches.

Geometry depends on neighbour and symmetry settings, radii, asymmetry decay,
moment policy and backend versions. Token bins and the optional charge field
can reuse per-site measurements. Threshold and selector changes reuse the
token index. Source identity and pre-geometry exclusions enter the cache key
in :mod:`envtok.store.cache`.
"""

import dataclasses
import enum
import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from envtok.profiles import CorpusPolicy, Profile
from envtok.tokenizer.chemenv import seeded_fallback_supported

TOKENIZER_IMPLEMENTATION = 2
"""Bumped whenever the tokeniser code changes results for fixed settings."""

BACKEND_PACKAGES = ("ase", "numpy", "pymatgen", "pymatgen-core", "scipy", "spglib")


def json_default(value: object) -> object:
    """Serialise enums, sets, paths and dataclasses for :mod:`json`."""
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, frozenset | set):
        return sorted(value)
    if isinstance(value, Path):
        return value.as_posix()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    raise TypeError(f"cannot fingerprint {type(value).__name__}")


def canonical_json(value: object) -> str:
    """Serialise ``value`` deterministically (sorted keys, no whitespace).

    Args:
        value: JSON-compatible data, dataclasses, enums, sets or paths.

    Returns:
        The canonical JSON text.
    """
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=json_default
    )


def digest(value: object) -> str:
    """Return the SHA-256 hex digest of the canonical JSON of ``value``."""
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def package_versions(
    names: tuple[str, ...] = BACKEND_PACKAGES,
) -> dict[str, str | None]:
    """Return installed versions of the named distributions (``None`` if absent)."""
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def geometry_payload(profile: Profile) -> dict[str, Any]:
    """Return everything that determines the committed partitions.

    The moment policy belongs here, not only in the token payload: with
    moments disabled, the stored raw moments are zero, noncollinear moments
    no longer fail a record, and spglib sees no ``magmom`` property, so the
    symmetry orbits differ too. A cache tokenised under one policy can
    therefore never be indexed under the other.
    """
    radii = profile.measures.radii
    return {
        "reference_commit": profile.reference_commit,
        "geometry": profile.geometry,
        "radii": {"name": radii.name, "max_z": radii.max_z, "values": radii.values},
        "asymmetry_lambda": profile.measures.asymmetry_lambda,
        "magnetic_policy": profile.magnetic_policy,
        "backend": package_versions(),
        "implementation": TOKENIZER_IMPLEMENTATION,
        "seeded_fallback": seeded_fallback_supported(),
    }


def corpus_payload(policy: CorpusPolicy) -> dict[str, Any]:
    """Return the corpus settings applied before geometry (not eligibility)."""
    return {
        "exclude_elements": sorted(policy.exclude_elements),
        "exclude_z_at_least": policy.exclude_z_at_least,
    }


def token_payload(profile: Profile) -> dict[str, Any]:
    """Return everything that determines token keys from raw measurements.

    The charge settings are included only when the charge field is enabled,
    so profiles without one keep the token fingerprint they always had.
    """
    payload: dict[str, Any] = {
        "geometry": digest(geometry_payload(profile)),
        "bins": profile.bins,
        "magnetic_policy": profile.magnetic_policy,
    }
    if profile.charge_enabled:
        payload["charge_policy"] = profile.charge_policy
        payload["charge_key"] = profile.charge_key
    return payload

"""ChemEnv regression checks on the reference corpus and real OMat24 cells."""

import json

import ase.io
import numpy as np
import pytest
from ase import Atoms
from helpers import FIXTURES, record_of

from envtok.fingerprint import geometry_payload
from envtok.profiles import REFERENCE_723696D, corpus_policy
from envtok.records import validate_record
from envtok.tokenizer import chemenv
from envtok.tokenizer.geometry import GeometryEngine
from envtok.tokenizer.pipeline import tokenize_record


@pytest.fixture(scope="module")
def omat24_frames() -> list[Atoms]:
    frames = ase.io.read(FIXTURES / "omat24.extxyz", index=":", format="extxyz")
    assert isinstance(frames, list)
    return frames


def test_omat24_cells_extend_the_bundled_sample(omat24_frames: list[Atoms]) -> None:
    sample = FIXTURES.parents[1] / "examples" / "omat24" / "small-sample"
    records = json.loads((sample / "provenance.json").read_text())["records"]
    parents = {atoms.info["parent_id"] for atoms in omat24_frames}
    assert len(parents) == len(omat24_frames) == 128
    assert parents.isdisjoint(row["parent_id"] for row in records)
    assert sum(map(len, omat24_frames)) == 906
    for atoms in omat24_frames:
        assert not validate_record(record_of(atoms, str(atoms.info["source_row_key"])))


def test_fallback_is_reproducible_per_record(
    omat24_frames: list[Atoms], engine: GeometryEngine
) -> None:
    # Native row 133 has four SH:13 sites with no separation-plane ordering.
    atoms = next(a for a in omat24_frames if a.info["source_row_key"] == 133)

    def raw(key: str) -> bytes:
        result = tokenize_record(
            record_of(atoms, key), REFERENCE_723696D, corpus_policy(), engine
        )
        assert [s.geometry for s in result.sites[:4]] == ["SH:13"] * 4
        return np.array([s.csm for s in result.sites], dtype=np.float64).tobytes()

    first = raw("1")
    assert raw("2") != first
    assert raw("1") == first


def test_changed_fallback_uses_upstream_and_invalidates_cache(
    engine: GeometryEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    def changed(*_args: object) -> str:
        return "upstream"

    assert geometry_payload(REFERENCE_723696D)["seeded_fallback"]
    name = "coordination_geometry_symmetry_measures_fallback_random"
    monkeypatch.setattr(chemenv.LocalGeometryFinder, name, changed)
    chemenv.seeded_fallback_supported.cache_clear()
    try:
        assert not geometry_payload(REFERENCE_723696D)["seeded_fallback"]
        assert getattr(engine.finder, name)(None) == "upstream"
    finally:
        chemenv.seeded_fallback_supported.cache_clear()

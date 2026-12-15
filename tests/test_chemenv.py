"""ChemEnv regression checks on the reference corpus and real OMat24 cells."""

import json

import ase.io
import pytest
from ase import Atoms
from helpers import FIXTURES, record_of

from envtok.records import validate_record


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

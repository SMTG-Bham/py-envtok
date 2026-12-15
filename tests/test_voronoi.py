"""The light-environment Voronoi list preserves the ChemEnv facet order."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from ase import Atoms
from pymatgen.analysis.chemenv.utils import coordination_geometry_utils as utils

from envtok.tokenizer import chemenv, voronoi
from envtok.tokenizer.pipeline import geometry_structure


def test_voronoi_lists_match(corpus_frames: list[Atoms]) -> None:
    assert chemenv.voronoi_supported()
    for atoms in corpus_frames[:12]:
        structure = geometry_structure(atoms, np.zeros(len(atoms)))
        reference: Any = voronoi.DetailedVoronoiContainer
        fast: Any = voronoi.LightVoronoiContainer
        left = reference(structure, isites=[0])
        right = fast(structure, isites=[0])
        assert left.voronoi_list2 == right.voronoi_list2
        assert (
            left.voronoi_list_coords[0].tobytes()
            == right.voronoi_list_coords[0].tobytes()
        )


def test_voronoi_infinite_vertex(corpus_frames: list[Atoms]) -> None:
    atoms = corpus_frames[0]
    structure = geometry_structure(atoms, np.zeros(len(atoms)))
    fast: Any = voronoi.LightVoronoiContainer

    cell = SimpleNamespace(ridge_points=np.array([[1, 0]]), ridge_vertices=[[-1]])
    with (
        patch.object(voronoi._qhull, "Voronoi", return_value=cell),
        pytest.raises(RuntimeError, match="infinite vertex"),
    ):
        fast(structure, isites=[0])


def test_flat_facet_uses_upstream_clipping(monkeypatch: pytest.MonkeyPatch) -> None:
    def rounded(*_args: Any) -> float:
        return 42.0

    monkeypatch.setattr(utils, "solid_angle", rounded)
    monkeypatch.setattr(np, "dot", lambda *_: 2.0)
    assert voronoi.solid_angle(np.zeros(3), list(np.eye(3))) == 42.0


def test_changed_voronoi_disables_shortcut(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(chemenv._VORONOI_METHODS, "solid_angle", "changed")
    chemenv.voronoi_supported.cache_clear()
    try:
        assert not chemenv.voronoi_supported()
    finally:
        chemenv.voronoi_supported.cache_clear()

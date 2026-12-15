"""The light-environment Voronoi list preserves the ChemEnv facet order."""

from itertools import product
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from ase import Atoms
from pymatgen.analysis.chemenv.utils import coordination_geometry_utils as utils

from envtok.tokenizer import chemenv, voronoi
from envtok.tokenizer.geometry import GeometryEngine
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


def test_sparse_cell_needs_the_independent_prominence_search(
    engine: GeometryEngine,
) -> None:
    # The eight more distant sites trim the two axial faces only in the
    # larger search. The two axial neighbours have the same rounded key.
    positions = [
        (0, 0, 0),
        (5.5, 0, 0),
        (-5.5, 0, 0),
        (0, 5.5, 0),
        (0, -5.5, 0),
        (0, 0, 8.415),
        (0, 0, -8.415),
        *product((-4, 4), (-4, 4), (-8.5, 8.5)),
    ]
    atoms = Atoms("Si15", positions=np.array(positions) + 9, cell=[18] * 3, pbc=True)
    structure = geometry_structure(atoms, np.zeros(len(atoms)))
    near, far, event = engine.light_environments(structure, [0])
    assert event is None
    assert len(near.neighbors_sets[0][0].neighb_sites) == 4
    assert len(far.neighbors_sets[0][0].neighb_sites) == 6
    small = engine.finder.detailed_voronoi.voronoi_list2[0]
    large = engine.voronoi.get_nn_info(structure, 0)
    assert max(r["normalized_angle"] for r in small if r["index"] in (5, 6)) > 0.47
    assert max(r["weight"] for r in large if r["site_index"] in (5, 6)) < 0.45
    chosen, event = engine.select_neighbour_set(near, far, structure, 0)
    assert chosen is near
    assert event is None
    assert engine.analyse(structure).sites[0].source == "chemenv-default"

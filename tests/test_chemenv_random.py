"""Per-record random fallback orderings, without changing NumPy's global RNG."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import ase.io
import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from helpers import record_of
from pymatgen.analysis.chemenv.coordination_environments import (
    coordination_geometry_finder as module,
)

from envtok.profiles import REFERENCE_723696D, corpus_policy
from envtok.tokenizer import chemenv
from envtok.tokenizer.chemenv import SeededLocalGeometryFinder, make_finder
from envtok.tokenizer.geometry import GeometryEngine
from envtok.tokenizer.pipeline import geometry_structure, stable_seed, tokenize_record


@pytest.fixture(autouse=True)
def fresh_support_check() -> Iterator[None]:
    chemenv.batched_supported.cache_clear()
    chemenv.seeded_supported.cache_clear()
    yield
    chemenv.batched_supported.cache_clear()
    chemenv.seeded_supported.cache_clear()


def fallback_case(symbol: str = "SH:13") -> tuple[Any, Any, Any]:
    finder = make_finder()
    finder.setup_test_perfect_environment(symbol, randomness=False, indices="ORDERED")
    geometry = finder.allcg.get_geometry_from_mp_symbol(symbol)
    perfect = module.AbstractGeometry.from_cg(
        geometry, centering_type="centroid", include_central_site_in_centroid=True
    ).points_wcs_ctwcc()
    return finder, geometry, perfect


def fallback(finder: Any, geometry: Any, perfect: Any, **options: Any) -> Any:
    return finder.coordination_geometry_symmetry_measures_fallback_random(
        geometry, points_perfect=perfect, **options
    )


def test_fallback_replays_the_record_seed() -> None:
    finder, geometry, perfect = fallback_case()
    finder.random_seed = stable_seed("record-a")
    first = fallback(finder, geometry, perfect)
    second = fallback(finder, geometry, perfect)
    np.testing.assert_equal(first, second)


def test_records_and_other_neighbour_sets_do_not_advance_the_stream() -> None:
    finder, geometry, perfect = fallback_case()
    finder.random_seed = stable_seed("record-a")
    first = fallback(finder, geometry, perfect)
    finder.random_seed = stable_seed("record-b")
    other = fallback(finder, geometry, perfect)
    assert not np.array_equal(first[1], other[1])
    finder.setup_test_perfect_environment("O:6", randomness=False, indices="ORDERED")
    six = finder.allcg.get_geometry_from_mp_symbol("O:6")
    points = module.AbstractGeometry.from_cg(
        six, centering_type="centroid", include_central_site_in_centroid=True
    ).points_wcs_ctwcc()
    fallback(finder, six, points)
    finder.setup_test_perfect_environment("SH:13", randomness=False, indices="ORDERED")
    finder.random_seed = stable_seed("record-a")
    np.testing.assert_equal(first, fallback(finder, geometry, perfect))


def test_polyhedron_and_local_geometry_have_distinct_streams() -> None:
    finder, octahedron, perfect = fallback_case("O:6")
    finder.random_seed = stable_seed("record-a")
    first = fallback(finder, octahedron, perfect)
    prism = finder.allcg.get_geometry_from_mp_symbol("T:6")
    other = fallback(finder, prism, perfect)
    assert not np.array_equal(first[1], other[1])
    finder.local_geometry = module.AbstractGeometry(
        central_site=[0, 0, 0],
        bare_coords=np.asarray(finder.local_geometry.coords) * 1.1,
        centering_type="centroid",
        include_central_site_in_centroid=True,
    )
    altered = fallback(finder, octahedron, perfect)
    assert not np.array_equal(first[1], altered[1])


def test_fallback_preserves_upstream_calculation_and_maps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    finder, geometry, perfect = fallback_case()
    finder.random_seed = stable_seed("record-a")
    default_rng = np.random.default_rng
    monkeypatch.setattr(np.random, "default_rng", lambda *_args: default_rng(13))
    actual = fallback(finder, geometry, perfect)
    stock = module.LocalGeometryFinder
    upstream: Any = stock.coordination_geometry_symmetry_measures_fallback_random
    expected = upstream(finder, geometry, points_perfect=perfect)
    np.testing.assert_equal(actual, expected)


def test_legacy_fallback_count_is_preserved() -> None:
    finder, geometry, perfect = fallback_case()
    finder.random_seed = stable_seed("record-a")
    expected = fallback(finder, geometry, perfect, n_random=3)
    with pytest.warns(DeprecationWarning, match="NRANDOM is deprecated"):
        actual = fallback(finder, geometry, perfect, NRANDOM=3)
    np.testing.assert_equal(actual, expected)
    assert len(actual[0]) == 3
    assert all(not part for part in fallback(finder, geometry, perfect, n_random=0))


@pytest.mark.parametrize("seed", [None, 17])
def test_unseeded_or_unknown_source_delegates_to_pymatgen(
    seed: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    finder: Any = SeededLocalGeometryFinder()
    finder.setup_test_perfect_environment("SH:13", randomness=False, indices="ORDERED")
    _, geometry, perfect = fallback_case()
    stock = module.LocalGeometryFinder
    original: Any = stock.coordination_geometry_symmetry_measures_fallback_random
    calls = []

    def changed(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(self, *args, **kwargs)
        calls.append(result)
        return result

    monkeypatch.setattr(
        module.LocalGeometryFinder,
        "coordination_geometry_symmetry_measures_fallback_random",
        changed,
    )
    finder.random_seed = seed
    result = fallback(finder, geometry, perfect, n_random=2)
    assert not chemenv.seeded_supported()
    assert len(calls) == 1
    assert result is calls[0]


def test_unknown_source_keeps_the_stock_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(chemenv, "_source_digest", lambda _name: None)
    engine = GeometryEngine(REFERENCE_723696D.geometry, REFERENCE_723696D.measures)
    assert type(engine.finder) is module.LocalGeometryFinder
    structure = geometry_structure(bulk("Al", "fcc", a=4.05), np.zeros(1))
    result = engine.analyse(structure, random_seed=17)
    assert result.chemenv_status == "ok"


def test_tokenizing_a_real_fallback_site_replays_raw_csm() -> None:
    source = (
        Path(__file__).resolve().parents[1]
        / "examples/omat24/small-sample/train.extxyz"
    )
    atoms = ase.io.read(source, index=30)
    assert isinstance(atoms, Atoms)
    record = record_of(atoms, "fallback-record")
    engine = GeometryEngine(REFERENCE_723696D.geometry, REFERENCE_723696D.measures)
    before = np.random.get_state(legacy=False)  # noqa: NPY002 - check caller state
    first = tokenize_record(record, REFERENCE_723696D, corpus_policy(), engine)
    other = record_of(record.atoms, "other-record")
    tokenize_record(other, REFERENCE_723696D, corpus_policy(), engine)
    second = tokenize_record(record, REFERENCE_723696D, corpus_policy(), engine)
    assert any(
        site.geometry == "SH:13" and site.csm is not None for site in first.sites
    )
    assert first == second
    np.testing.assert_equal(np.random.get_state(legacy=False), before)  # noqa: NPY002
    assert engine.finder.random_seed == stable_seed(record.record_id)
    engine.analyse(geometry_structure(bulk("Al", "fcc", a=4.05), np.zeros(1)))
    assert engine.finder.random_seed is None

"""ChemEnv regression checks on the reference corpus and real OMat24 cells."""

import json
import os
from typing import Any
from unittest.mock import patch

import ase.io
import numpy as np
import pytest
from ase import Atoms
from helpers import FIXTURES, record_of

from envtok.fingerprint import geometry_payload
from envtok.profiles import REFERENCE_723696D, corpus_policy
from envtok.records import validate_record
from envtok.tokenizer import chemenv
from envtok.tokenizer.geometry import GeometryEngine, symmetry_representatives
from envtok.tokenizer.pipeline import geometry_structure, tokenize_record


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

    structure = geometry_structure(atoms, np.zeros(len(atoms)))
    before = _light_sites(engine.light_environments(structure, [0])[0])
    first = raw("1")
    assert raw("2") != first
    assert raw("1") == first
    assert _light_sites(engine.light_environments(structure, [0])[0]) == before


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


_LightSite = tuple[str, bytes | None, list[tuple[int, tuple[int, ...]]]]


def _light_sites(light: Any) -> list[_LightSite | None] | None:
    if light is None:
        return None
    sites: list[_LightSite | None] = []
    for environments, sets in zip(
        light.coordination_environments, light.neighbors_sets, strict=True
    ):
        if environments is None:
            assert sets is None
            sites.append(None)
            continue
        (env,), (neighbours,) = environments, sets
        csm = env["csm"]
        sites.append(
            (
                env["ce_symbol"],
                None if csm is None else np.float64(csm).tobytes(),
                [
                    (n["index"], tuple(n["image_cell"]))
                    for n in neighbours.neighb_indices_and_images
                ],
            )
        )
    return sites


@pytest.fixture(scope="module")
def comparison_frames(
    corpus_frames: list[Atoms],
    omat24_frames: list[Atoms],
) -> list[Atoms]:
    real = (
        omat24_frames
        if os.getenv("ENVTOK_FULL_OMAT24")
        else [omat24_frames[i] for i in (0, 13, 24, 50, 127)]
    )
    return [*corpus_frames, *real]


def test_both_cutoffs_match_full_scoring(
    engine: GeometryEngine,
    comparison_frames: list[Atoms],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert chemenv.cutoffs_supported()
    for atoms in comparison_frames:
        structure = geometry_structure(atoms, atoms.get_initial_magnetic_moments())
        equivalent, _, _ = symmetry_representatives(structure, engine.settings)
        reps = list(dict.fromkeys(equivalent))
        with monkeypatch.context() as context:
            context.setattr(chemenv, "cutoffs_supported", lambda: False)
            left, right, event = engine.light_environments(structure, reps)
        default, extended, actual = engine.light_environments(structure, reps)
        assert actual == event, atoms.info["sid"]
        if "source_row_key" in atoms.info:
            assert event is None, atoms.info["sid"]
        assert _light_sites(default) == _light_sites(left), atoms.info["sid"]
        assert _light_sites(extended) == _light_sites(right), atoms.info["sid"]


def test_early_choice_matches_both_fits(
    engine: GeometryEngine, comparison_frames: list[Atoms]
) -> None:
    original = engine.light_environments

    def both(structure: Any, reps: list[int], **_options: Any) -> Any:
        return original(structure, reps)

    saved = 0
    for seed, atoms in enumerate(comparison_frames):
        structure = geometry_structure(atoms, atoms.get_initial_magnetic_moments())
        with patch.object(
            engine.finder,
            "setup_local_geometry",
            wraps=engine.finder.setup_local_geometry,
        ) as fits:
            with patch.object(engine, "light_environments", both):
                expected = engine.analyse(structure, seed=seed)
            count = fits.call_count
            fits.reset_mock()
            result = engine.analyse(structure, seed=seed)
            assert result == expected, atoms.info["sid"]
            assert fits.call_count <= len(result.sites)
            saved += count - fits.call_count
    assert saved > 0


def test_early_voronoi_failure_keeps_the_default_and_event(
    engine: GeometryEngine, corpus_frames: list[Atoms], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_args: Any) -> None:
        raise ValueError("Voronoi failed")

    monkeypatch.setattr(engine.voronoi, "get_nn_info", fail)
    atoms = corpus_frames[9]  # SrTiO3 normally chooses the extended O shell.
    result = engine.analyse(geometry_structure(atoms, np.zeros(len(atoms))))
    assert result.chemenv_status == "ok"
    assert all(site.source == "chemenv-default" for site in result.sites.values())
    assert [(e.stage, e.message) for e in result.events] == [
        ("neighbour_selection", "Voronoi failed")
    ]


@pytest.mark.parametrize("batch", [False, True])
def test_hints_and_source_changes_score_all_sets(
    corpus_frames: list[Atoms], monkeypatch: pytest.MonkeyPatch, batch: bool
) -> None:
    monkeypatch.setattr(chemenv, "batched_supported", lambda: batch)
    settings = REFERENCE_723696D.geometry
    engine = GeometryEngine(settings, REFERENCE_723696D.measures)
    atoms = corpus_frames[2]  # Rattled NaCl has several sets per site.
    engine.finder.setup_structure(geometry_structure(atoms, np.zeros(len(atoms))))

    def scored(**options: Any) -> set[tuple[int, int]]:
        se = engine.finder.compute_structure_environments(
            only_cations=False, only_indices=[0], **options
        )
        return {
            (cn, i)
            for cn, envs in se.ce_list[0].items()
            for i, env in enumerate(envs)
            if env is not None
        }

    full = scored()
    assert scored(cutoffs=settings) < full
    assert full <= scored(cutoffs=settings, get_from_hints=True)
    assert scored() == full
    name = "SimplestChemenvStrategy._get_cn_map_cache"
    monkeypatch.setitem(chemenv._CUTOFF_METHODS, name, "changed")
    chemenv.cutoffs_supported.cache_clear()
    try:
        assert scored(cutoffs=settings) == full
    finally:
        chemenv.cutoffs_supported.cache_clear()


def test_reference_only_fits_keep_the_same_measures(
    engine: GeometryEngine, corpus_frames: list[Atoms], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert chemenv.reference_measure_supported()
    atoms = corpus_frames[2]
    structure = geometry_structure(atoms, np.zeros(len(atoms)))
    method = "_update_results_all_csms"
    with patch.object(
        engine.finder, method, wraps=getattr(engine.finder, method)
    ) as extra:
        left = engine.light_environments(structure, [0])
        assert left[2] is None
        extra.assert_not_called()
        monkeypatch.setitem(
            chemenv._MEASURE_METHODS, "ChemicalEnvironments.minimum_geometry", "changed"
        )
        chemenv.reference_measure_supported.cache_clear()
        try:
            assert not chemenv.reference_measure_supported()
            right = engine.light_environments(structure, [0])
        finally:
            chemenv.reference_measure_supported.cache_clear()
        assert extra.called
    assert right[2] is None
    assert _light_sites(left[0]) == _light_sites(right[0])
    assert _light_sites(left[1]) == _light_sites(right[1])


def test_restricted_conditions_restore_the_original_random_slot(
    engine: GeometryEngine, omat24_frames: list[Atoms], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Native row 92 has a CN 6 set whose index changes when conditions 2 to 4
    # are omitted. Force the lazy seed lookup even for a non-random model.
    atoms = next(a for a in omat24_frames if a.info["source_row_key"] == 92)
    structure = geometry_structure(atoms, np.zeros(len(atoms)))
    finder = engine.finder
    seen = []
    original = finder._fit_reference

    def probe(se: Any, neighbours: Any) -> None:
        original(se, neighbours)
        if len(neighbours) == 6:
            seen.append((finder._set_key, finder._fallback_key()))
            assert finder._fallback_key() == seen[-1][1]

    monkeypatch.setattr(finder, "_fit_reference", probe)
    _, _, event = engine.light_environments(structure, [16])
    assert event is None
    assert seen == [((16, 6, 1), (16, 6, 2))]
    assert finder._restricted_set is None

"""Compare plane arithmetic and separation ordering to the installed ChemEnv."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from pymatgen.analysis.chemenv.utils import coordination_geometry_utils as utils

from envtok.tokenizer.planes import _Plane, separation_plane, separations


def test_plane_coefficients_and_projections() -> None:
    rng = np.random.default_rng(39)
    triples = list(rng.normal(size=(500, 3, 3)))
    triples.append(np.array([[1, 1.000000404999918e-8, 0], [0, 0.0009, -1], [0, 0, 0]]))
    for x in [0.0, 1e-8, np.nextafter(1e-8, np.inf), 1e-7, -1e-7]:
        triples.append(np.array([[1.0, x, 0], [0, 0, 1], [0, 0, 0]]))
        triples.append(np.array([[x, 1.0, 0], [x, 0, 1], [x, 0, 0]]))
    for a, b, c in triples:
        plane = separation_plane(a, b, c)
        if utils.collinear(a, b, c):
            assert plane is None
            continue
        stock: Any = utils.Plane.from_3points(a, b, c)
        assert plane.coefficients.tobytes() == stock.coefficients.tobytes()
        assert plane._crosses_origin == stock._crosses_origin
        points = rng.normal(size=(10, 3))
        for _ in range(2):
            assert np.array_equal(
                plane.project_and_to2dim_ordered_indices(points),
                stock.project_and_to2dim_ordered_indices(points),
            )


def test_second_normalisation_can_reverse_the_plane() -> None:
    # A first component exactly at the zero tolerance becomes significant
    # on re-normalising. Exercise this independently of the BLAS dot kernel.
    normal = np.array([-1e-8, 1.0 - 3e-16, 0.0])
    a, b, c = np.eye(3)
    expected: Any = utils.Plane([*normal, -np.dot(normal, a)], p1=a, p2=b, p3=c)
    plane = _Plane(a, b, c, normal)
    assert plane.normal_vector[0] > 0
    assert plane.coefficients.tobytes() == expected.coefficients.tobytes()


def test_degenerate_planes_follow_pymatgen() -> None:
    a, b = np.zeros(3), np.ones(3)
    assert separation_plane(a, b, 2 * b) is None
    with pytest.warns(RuntimeWarning):
        assert np.isnan(separation_plane(a, a, b).coefficients).all()


def test_first_plane_visits_and_cached_separations() -> None:
    points = np.array([[1.0, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])
    geometry = SimpleNamespace(
        cn=4, coords=points, _coords=points, central_site=np.zeros(3)
    )
    key = (0, 4, 0)
    models = SimpleNamespace(
        minpoints={4: 2},
        maxpoints={4: 3},
        maxpoints_inplane={4: 4},
        separations_cg={4: [key]},
    )
    cache = SimpleNamespace(local_planes={}, separations={})
    first = list(separations(geometry, models, cache, key))
    assert len(first) == 8  # four adjacent pairs and all triples
    assert list(separations(geometry, models, cache, key)) == [first[-1]]
    assert not list(separations(geometry, models, cache, (1, 2, 1)))

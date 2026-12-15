"""Three-point planes and ordered separations for the verified ChemEnv search.

Adapted from pymatgen (MIT License, Copyright (c) 2011-2012 MIT & The Regents
of the University of California, through Lawrence Berkeley National Laboratory,
see LICENSES/pymatgen-MIT.txt). Keep the operation order of collinear,
Plane.from_3points and Plane.__init__ even at grouping boundaries.
"""

import itertools
from collections.abc import Iterator
from typing import Any

import numpy as np
import numpy.typing as npt
from pymatgen.analysis.chemenv.utils import coordination_geometry_utils as utils
from typing_extensions import override

Vector = npt.NDArray[np.float64]
Plane = utils.Plane
_COMPONENT_TOLERANCE = 1e-8
_ORIGIN_TOLERANCE = 1e-7
_PAIR = 2


def cross(a: Vector, b: Vector) -> Vector:
    """NumPy's cross product for two three-component float64 vectors."""
    return np.array(
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    )


def _negative(unit: Vector) -> bool:
    # np.isclose(x, 0) uses the absolute tolerance alone.
    return bool(next(x for x in unit if abs(x) > _COMPONENT_TOLERANCE) < 0)


class _Plane(Plane):
    """A plane with three known points and a precomputed unit normal."""

    def __init__(self, a: Vector, b: Vector, c: Vector, normal: Vector) -> None:
        if _negative(normal):
            normal = -normal
        offset = -np.dot(normal, a)
        # pymatgen normalises twice. Rounding here affects group membership.
        length = np.linalg.norm(normal)
        normal /= length
        if _negative(normal):
            normal = -normal
            offset = -offset
        offset /= length
        self._coefficients = np.array([*normal, offset])
        self._crosses_origin = np.abs(offset) <= _ORIGIN_TOLERANCE
        self.p1, self.p2, self.p3 = a, b, c
        self.vector_to_origin = offset * normal
        self.e1: Vector | None = None
        self.e2: Vector | None = None
        self.e3 = self.normal_vector = normal

    @override
    def orthonormal_vectors(self) -> list[Vector | None]:
        """Compute the projection basis once per plane."""
        if self.e1 is None:
            diff = self.p2 - self.p1
            self.e1 = diff / np.linalg.norm(diff)
            self.e2 = cross(self.e3, self.e1)
        return [self.e1, self.e2, self.e3]


def separation_plane(a: Vector, b: Vector, c: Vector) -> Any:
    """Reject collinear triples and reuse the cross product of the others."""
    normal = cross(a - c, b - c)
    length = np.linalg.norm(normal)
    if not np.isfinite(length) or length == 0:
        # In particular, coincident points can pass the strict area test.
        return None if utils.collinear(a, b, c) else Plane.from_3points(a, b, c)
    sides = sorted(
        (np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b))
    )
    if 0.5 * length < 0.25 * (0.5 * sides[0] * sides[1]):
        return None
    return _Plane(a, b, c, normal / length)


def _groups(plane: Any, points: Vector, limit: int) -> Iterator[Any]:
    groups = plane.distances_indices_groups(points, delta_factor=0.1, sign=True)[2]
    for count in range(1, len(groups) + 1):
        inside = [i for group in groups[:count] for i, _ in group]
        if len(inside) > limit:
            break
        outside = list(itertools.chain.from_iterable(groups[count:]))
        left = [i for i, sign in outside if sign < 0]
        right = [i for i, sign in outside if sign > 0]
        yield utils.sort_separation_tuple([left, inside, right])


def separations(
    geometry: Any, models: Any, neighbours: Any, wanted: tuple[int, ...]
) -> Iterator[tuple[Any, Any]]:
    """Visit every first-pass match, then reuse unique separations in order.

    Different planes can give the same separation. The first algorithm sees
    all matches while later algorithms see the last plane for each key at
    its original insertion position, exactly as in the upstream search.
    """
    cached = neighbours.separations
    if neighbours.local_planes:
        yield from cached.get(wanted, {}).values()
        return
    cn = geometry.cn
    for size in range(models.minpoints[cn], min(models.maxpoints[cn], 3) + 1):
        for indices in itertools.combinations(range(cn), size):
            points = [geometry.coords[i] for i in indices]
            if size == _PAIR:
                points.append(geometry.central_site)
            plane = separation_plane(*points)
            neighbours.local_planes[indices] = plane
            if plane is None:
                continue
            # Match the exact points used for the upstream distance test.
            coords = geometry._coords  # noqa: SLF001
            for key in _groups(plane, coords, models.maxpoints_inplane[cn]):
                sizes = tuple(map(len, key))
                if sizes in models.separations_cg[cn]:
                    match = (plane, [np.array(g, dtype=np.int64) for g in key])
                    cached.setdefault(sizes, {})[key] = match
                    if sizes == wanted:
                        yield match

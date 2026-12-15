"""Voronoi facets for the periodic light-environment search.

Adapted from pymatgen's DetailedVoronoiContainer and solid_angle (MIT License,
Copyright (c) 2011-2012 MIT & The Regents of the University of California,
through Lawrence Berkeley National Laboratory, see LICENSES/pymatgen-MIT.txt).
"""

import math
from typing import Any

import numpy as np
from pymatgen.analysis.chemenv.coordination_environments import voronoi
from pymatgen.analysis.chemenv.utils import coordination_geometry_utils as utils
from typing_extensions import override

from envtok.tokenizer.planes import Vector, cross

DetailedVoronoiContainer = voronoi.DetailedVoronoiContainer
_qhull: Any = voronoi


def solid_angle(center: Vector, vertices: list[Vector]) -> float:
    """Sum the same edge angles in order, reusing edge normals and lengths."""
    offsets = [point - center for point in vertices]
    offsets.append(offsets[0])
    normals = [cross(offsets[i + 1], offsets[i]) for i in range(len(vertices))]
    lengths = [np.linalg.norm(normal) for normal in normals]
    normals.append(normals[0])
    lengths.append(lengths[0])
    phi = 0.0
    for i in range(len(vertices)):
        cosine = -np.dot(normals[i], normals[i + 1]) / (lengths[i] * lengths[i + 1])
        try:
            phi += math.acos(cosine)
        except ValueError:
            # Leave nearly flat facets and the tolerance for clipping to ChemEnv.
            return float(utils.solid_angle(center, vertices))
    return phi + (2 - len(vertices)) * math.pi


class LightVoronoiContainer(DetailedVoronoiContainer):
    """Construct the original Qhull cells and traverse only central ridges."""

    @override
    def setup_voronoi_list(self, indices: list[int], voronoi_cutoff: float) -> None:
        """Preserve tie order, periodic-image matching and normalised weights."""
        structure = self.structure
        self.voronoi_list2 = [None] * len(structure)
        self.voronoi_list_coords: Any = [None] * len(structure)
        neighbours = structure.get_all_neighbors(voronoi_cutoff, include_index=True)
        for index in indices:
            site = structure[index]
            ordered = [(site, 0.0, index), *neighbours[index]]
            ordered.sort(key=lambda row: row[1])
            cell = _qhull.Voronoi(
                points=[row[0].coords for row in ordered], qhull_options="o Fv"
            )
            ridges = cell.ridge_points
            central = np.flatnonzero((ridges[:, 0] == 0) | (ridges[:, 1] == 0))
            results = []
            maximum, minimum = 0.0, 10000.0
            for ridge in central:
                vertices = cell.ridge_vertices[ridge]
                if -1 in vertices:
                    raise RuntimeError(
                        "This structure is pathological, infinite vertex in the "
                        "voronoi construction"
                    )
                other = ordered[max(ridges[ridge])]
                angle = solid_angle(site.coords, [cell.vertices[i] for i in vertices])
                maximum = max(angle, maximum)
                minimum = min(minimum, other[1])
                # The reference takes the first matching image, including
                # when several sites fall within the periodic tolerance.
                match = next(
                    (
                        j
                        for j, s in enumerate(structure)
                        if other[0].is_periodic_image(s, tolerance=1e-6)
                    ),
                    int(ridge),
                )
                results.append(
                    {
                        "site": other[0],
                        "angle": angle,
                        "distance": other[1],
                        "index": match,
                    }
                )
            for entry in results:
                entry["normalized_angle"] = entry["angle"] / maximum
                entry["normalized_distance"] = entry["distance"] / minimum
            self.voronoi_list2[index] = results
            self.voronoi_list_coords[index] = np.array(
                [d["site"].coords for d in results]
            )

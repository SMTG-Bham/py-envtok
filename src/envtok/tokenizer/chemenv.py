"""Batch continuous symmetry measures for ChemEnv's separation-plane search.

Score candidate neighbour orderings as stacked arrays with the same memory
alignment, dot products and SVD as pymatgen's per-ordering routine.
:func:`make_finder` enables batching only when the upstream source digest
matches and a local numerical check reproduces pymatgen's results exactly.
Otherwise it returns the upstream finder.

The ordering set-up in ``BatchedLocalGeometryFinder`` is adapted from
pymatgen (MIT License, Copyright (c) 2011-2012 MIT & The Regents of the
University of California, through Lawrence Berkeley National Laboratory; see
LICENSES/pymatgen-MIT.txt).
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import warnings
from typing import Any

import numpy as np
import numpy.typing as npt
from pymatgen.analysis.chemenv.coordination_environments import (
    coordination_geometry_finder as finder_module,
)
from typing_extensions import override

LocalGeometryFinder = finder_module.LocalGeometryFinder

_MIRRORED = {
    "symmetry_measure": (
        "d38596e244b075796ba92c9793f47efe1cd8e418991b49765ce99e05cfb8993c"
    ),
    "find_rotation": "53d3f13c09a12f7ac98ad736694223d4ac2ea9b40a70c0d50edc5cc6010aa2d7",
    "find_scaling_factor": (
        "b4bb728fb97dfc9ccf81bd9c43a69b673bdf960133dd4f584ad90937ee00b30a"
    ),
    "LocalGeometryFinder._cg_csm_separation_plane_optim2": (
        "e6c0af9f94e8600e8b1e3a7fac549db52f04fdbbd9cc5e15ee10b3b944a4d2c2"
    ),
    "AbstractGeometry.points_wcs_ctwcc": (
        "8d77492bdd378b0bf2bc16c7247cfe856def2c5a4c5b67c4b12f0a8c5bff10b5"
    ),
}
"""SHA-256 of the pymatgen source the override reproduces (2026.9.23 to 2026.10.24)."""


_FALLBACK_MIRRORED = "336acefa5a326d484e9f56edc5c12f11ef13a0edf24c7603d236cf8c77d721fd"
"""SHA-256 of pymatgen's random fallback, whose calculation is preserved below."""


def _source_digest(qualname: str) -> str | None:
    target: Any = finder_module
    for part in qualname.split("."):
        target = getattr(target, part, None)
    try:
        return hashlib.sha256(inspect.getsource(target).encode()).hexdigest()
    except (OSError, TypeError):
        return None


@functools.cache
def batched_supported() -> bool:
    """Whether the batched finder reproduces the installed pymatgen exactly.

    pymatgen's code must match the source the override mirrors, and on this
    machine's BLAS the batched measures must equal pymatgen's, bit for bit, on
    a fixed set of orderings.
    """
    if getattr(finder_module, "svd", None) is not np.linalg.svd:
        return False
    if any(_source_digest(name) != digest for name, digest in _MIRRORED.items()):
        return False
    return _agrees_with_pymatgen()


@functools.cache
def seeded_supported() -> bool:
    """Whether the installed random fallback matches the seeded override."""
    return (
        _source_digest(
            "LocalGeometryFinder.coordination_geometry_symmetry_measures_fallback_random"
        )
        == _FALLBACK_MIRRORED
    )


def _agrees_with_pymatgen() -> bool:
    """Compare batched and per-call measures on fixed random orderings."""
    rng = np.random.default_rng(20261125)
    for points in range(2, 16):
        perfect = rng.normal(size=(points, 3))
        base = perfect + rng.normal(scale=0.1, size=(points, 3))
        distorted = np.stack([base[rng.permutation(points)] for _ in range(5)])
        measures, scales, rotations = symmetry_measures(distorted, perfect)
        for index, ordering in enumerate(distorted):
            expected = finder_module.symmetry_measure(ordering, perfect)
            if (
                measures[index] != expected["symmetry_measure"]
                or scales[index].tobytes() != expected["scaling_factor"].tobytes()
                or rotations[index].tobytes() != expected["rotation_matrix"].tobytes()
            ):
                return False
    return True


def make_finder(**options: Any) -> Any:
    """A ``LocalGeometryFinder``, batched when the installed pymatgen allows it."""
    finder: type[Any]
    if batched_supported():
        finder = BatchedLocalGeometryFinder
    elif seeded_supported():
        finder = SeededLocalGeometryFinder
    else:
        finder = LocalGeometryFinder
    return finder(**options)


_ALIGNMENT = 16
"""Byte alignment of NumPy's fresh arrays, which pymatgen's sums run over."""


def _aligned_rows(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Copy ``(count, n)`` values into rows that each start on a 16-byte boundary.

    pymatgen's sums run over freshly allocated arrays. Some OpenBLAS dot
    kernels take a different summation path for unaligned data, so each
    ordering's row is aligned like a fresh array.
    """
    count, columns = values.shape
    items = _ALIGNMENT // values.itemsize
    stride = -(-columns // items) * items
    buffer = np.empty(count * stride + items)
    start = (-buffer.ctypes.data // values.itemsize) % items
    rows = buffer[start : start + count * stride].reshape(count, stride)[:, :columns]
    rows[...] = values
    return rows


def _dots(
    left: npt.NDArray[np.float64], right: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Each row's BLAS dot product, as ``tensordot`` computes a full contraction."""
    products: npt.NDArray[np.float64] = np.matmul(left[:, None, :], right[:, :, None])[
        :, 0, 0
    ]
    return products


def symmetry_measures(
    distorted: npt.NDArray[np.float64], perfect: npt.NDArray[np.float64]
) -> tuple[list[float], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Continuous symmetry measures of stacked orderings against one polyhedron.

    Args:
        distorted: ``(orderings, points, 3)`` local points, one ordering each.
        perfect: ``(points, 3)`` model points.

    Returns:
        Each ordering's symmetry measure, scaling factor and rotation matrix,
        bit-for-bit those of pymatgen's ``symmetry_measure``.
    """
    count, points, _ = distorted.shape
    columns = 3 * points
    # find_rotation: H = distorted.T @ perfect, then Vt.T @ U.T from its SVD.
    u, _, vt = np.linalg.svd(np.matmul(distorted.transpose(0, 2, 1), perfect))
    rotations = np.matmul(vt.transpose(0, 2, 1), u.transpose(0, 2, 1))
    # find_scaling_factor: full contractions are BLAS dot products, as in tensordot,
    # over rows aligned like the fresh arrays pymatgen sums.
    rotated = np.matmul(rotations, distorted.transpose(0, 2, 1)).transpose(0, 2, 1)
    flat = _aligned_rows(rotated.reshape(count, columns))
    model = np.broadcast_to(perfect.reshape(columns), (count, columns))
    numerator = _dots(flat, model)
    denominator = _dots(flat, flat)
    scales = numerator / denominator
    # symmetry_measure: squared error of the scaled rotation, relative to perfect.
    difference = perfect - rotated * scales[:, None, None]
    deviations = _aligned_rows(difference.reshape(count, columns))
    error = _dots(deviations, deviations)
    norm = float(perfect.ravel().dot(perfect.ravel()))
    measures = [0.0] * count if norm == 0.0 else ((error / norm) * 100.0).tolist()
    return measures, scales, rotations


class SeededLocalGeometryFinder(LocalGeometryFinder):
    """A finder with reproducible random fallback orderings for one record.

    ``random_seed=None`` preserves pymatgen's unseeded fallback. With a seed,
    each local geometry and polyhedron has its own stream, independent of
    which other neighbour sets were evaluated first. Unknown upstream code is
    left unchanged rather than mirroring an unverified implementation.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Create the finder with unseeded fallback until a record is analysed."""
        super().__init__(*args, **kwargs)
        self.random_seed: int | None = None

    @override
    def coordination_geometry_symmetry_measures_fallback_random(
        self,
        coordination_geometry: Any,
        n_random: int = 10,
        points_perfect: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Use a private RNG while preserving pymatgen's fallback calculation."""
        if self.random_seed is None or not seeded_supported():
            upstream: Any = (
                super().coordination_geometry_symmetry_measures_fallback_random
            )
            return upstream(
                coordination_geometry,
                n_random=n_random,
                points_perfect=points_perfect,
                **kwargs,
            )
        if "NRANDOM" in kwargs:
            warnings.warn(
                "NRANDOM is deprecated, use n_random instead",
                category=DeprecationWarning,
                stacklevel=2,
            )
            n_random = kwargs.pop("NRANDOM")
        material = (
            f"{self.random_seed}\0{coordination_geometry.mp_symbol}\0".encode()
            + np.asarray(self.local_geometry.points_wcs_ctwcc(), dtype="<f8").tobytes()
        )
        digest = hashlib.blake2b(material, digest_size=16).digest()
        rng = np.random.default_rng(int.from_bytes(digest, "little"))
        measures = []
        permutations = []
        algorithms = []
        local2perfect_maps = []
        perfect2local_maps = []
        for _ in range(n_random):
            permutation = rng.permutation(coordination_geometry.coordination_number)
            permutations.append(permutation)
            p2l = {}
            l2p = {}
            for perfect_index, local_index in enumerate(permutation):
                p2l[perfect_index] = local_index
                l2p[local_index] = perfect_index
            perfect2local_maps.append(p2l)
            local2perfect_maps.append(l2p)
            distorted = self.local_geometry.points_wcs_ctwcc(permutation=permutation)
            info = finder_module.symmetry_measure(
                points_distorted=distorted, points_perfect=points_perfect
            )
            info["translation_vector"] = self.local_geometry.centroid_with_centre
            measures.append(info)
            algorithms.append("APPROXIMATE_FALLBACK")
        return (
            measures,
            permutations,
            algorithms,
            local2perfect_maps,
            perfect2local_maps,
        )


class BatchedLocalGeometryFinder(SeededLocalGeometryFinder):
    """``LocalGeometryFinder`` scoring each separation plane's orderings at once."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Create the finder; see pymatgen's ``LocalGeometryFinder``."""
        super().__init__(*args, **kwargs)
        self._orderings: dict[int, tuple[Any, npt.NDArray[np.intp]]] = {}
        self._projected_geometry: Any = None
        self._projections: dict[tuple[int, bytes], tuple[Any, Any]] = {}

    def _ordering_array(self, orderings: Any) -> npt.NDArray[np.intp]:
        """The algorithm's orderings as one array, converted once per list."""
        cached = self._orderings.get(id(orderings))
        if cached is None or cached[0] is not orderings:
            cached = (orderings, np.asarray(orderings, dtype=np.intp))
            self._orderings[id(orderings)] = cached
        return cached[1]

    def _anticlockwise(self, local_plane: Any, indices: npt.NDArray[np.intp]) -> Any:
        """Anticlockwise order of the given neighbours around ``local_plane``.

        The same plane and neighbours recur for every geometry sharing a
        separation, so results are kept until the local geometry changes.
        """
        geometry = self.local_geometry
        if self._projected_geometry is not geometry:
            self._projected_geometry = geometry
            self._projections = {}
        key = (id(local_plane), indices.tobytes())
        cached = self._projections.get(key)
        if cached is None or cached[0] is not local_plane:
            points = geometry.coords.take(indices, axis=0)
            cached = (
                local_plane,
                local_plane.project_and_to2dim_ordered_indices(points),
            )
            self._projections[key] = cached
        return cached[1]

    @override
    def _cg_csm_separation_plane_optim2(
        self,
        coordination_geometry: Any,
        sepplane: Any,
        local_plane: Any,
        points_perfect: Any = None,
        separation_indices: Any = None,
    ) -> tuple[list[dict[str, Any]], list[Any], list[str], bool]:
        """Score every ordering of one separation plane; see pymatgen."""
        argref_separation = sepplane.argsorted_ref_separation_perm
        geometry = self.local_geometry
        if sepplane.ordered_plane:
            separation_indices = [arr.astype(np.intp) for arr in separation_indices]
            if sepplane.ordered_point_groups[0]:
                ordind_s0 = self._anticlockwise(local_plane, separation_indices[0])
                sep0 = separation_indices[0].take(ordind_s0)
            else:
                sep0 = separation_indices[0]
            if sepplane.ordered_point_groups[1]:
                ordind_s2 = self._anticlockwise(local_plane, separation_indices[2])
                sep2 = separation_indices[2].take(ordind_s2)
            else:
                sep2 = separation_indices[2]
            ordind = self._anticlockwise(local_plane, separation_indices[1])
            inp1 = separation_indices[1].take(ordind)
            separation_perm = np.concatenate((sep0, inp1, sep2))
        else:
            separation_perm = np.concatenate(separation_indices)

        if self.plane_safe_permutations:
            sep_perms = sepplane.safe_separation_permutations(
                ordered_plane=sepplane.ordered_plane,
                ordered_point_groups=sepplane.ordered_point_groups,
            )
        else:
            sep_perms = sepplane.permutations
        if not len(sep_perms):
            return [], [], [], False

        permutations = separation_perm.take(self._ordering_array(sep_perms)).take(
            argref_separation, axis=1
        )
        # points_wcs_ctwcc(permutation): the centre, then the ordered neighbours.
        distorted = np.empty((len(permutations), permutations.shape[1] + 1, 3))
        distorted[:, 0] = geometry.points_wcs_ctwcc()[0]
        distorted[:, 1:] = geometry.points_wocs_ctwcc().take(permutations, axis=0)
        perfect = np.asarray(points_perfect, dtype=np.float64)
        measures, scales, rotations = symmetry_measures(distorted, perfect)
        translation = geometry.centroid_with_centre
        results = [
            {
                "symmetry_measure": measure,
                "scaling_factor": scale,
                "rotation_matrix": rotation,
                "translation_vector": translation,
            }
            for measure, scale, rotation in zip(
                measures, scales, rotations, strict=True
            )
        ]
        algorithms = [sepplane.algorithm_type] * len(results)
        return results, list(permutations), algorithms, False

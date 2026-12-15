"""Reproducible continuous symmetry measures for ChemEnv's separation-plane search.

Score candidate neighbour orderings as stacked arrays with the same memory
alignment, dot products and SVD as pymatgen's per-ordering routine.
:func:`make_finder` enables batching only when the upstream source digest
matches and a local numerical check reproduces pymatgen's results exactly.
The random fallback and cutoff selection have independent source checks.

The cutoff lookup, ordering set-up and random fallback are adapted from
pymatgen (MIT License, Copyright (c) 2011-2012 MIT & The Regents of the
University of California, through Lawrence Berkeley National Laboratory; see
LICENSES/pymatgen-MIT.txt).
"""

from __future__ import annotations

import functools
import hashlib
import inspect
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from pymatgen.analysis.chemenv.coordination_environments import (
    chemenv_strategies,
    structure_environments,
    voronoi,
)
from pymatgen.analysis.chemenv.coordination_environments import (
    coordination_geometry_finder as finder_module,
)
from pymatgen.core.periodic_table import Species
from typing_extensions import override

from envtok.tokenizer.planes import separations
from envtok.tokenizer.voronoi import LightVoronoiContainer

if TYPE_CHECKING:
    from envtok.profiles.reference import GeometrySettings

LocalGeometryFinder = finder_module.LocalGeometryFinder
StructureEnvironments = structure_environments.StructureEnvironments
ChemicalEnvironments = structure_environments.ChemicalEnvironments
_UNDEFINED: Any = "undefined"  # pymatgen sentinel for list-valued valences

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


_CUTOFF_METHODS = {
    "LocalGeometryFinder.compute_structure_environments": (
        "db4e5535ea113b7e70ca5fcee5c243c13f6865247749bb4e5843ba1ed6159029"
    ),
    "LocalGeometryFinder.update_nb_set_environments": (
        "f9cf56eda667bb3bb23ae08ac9842a55c3dbc7acc94086d198c682097c2b6a53"
    ),
    "StructureEnvironments.init_neighbors_sets": (
        "437a0be991d1459cc254266857a7dbda41c90403ac33b03a16a3eb11ed4bc243"
    ),
    "StructureEnvironments.add_neighbors_set": (
        "36bf246fa45100582ee82f83e9713fc0c8892c39aee6b4252b353b9010baa77a"
    ),
    "LightStructureEnvironments.from_structure_environments": (
        "f2850b08b4e7078c38b0c1953401ecb2a953edc2d83cad1ab6e3fa43b6b8f73b"
    ),
    "SimplestChemenvStrategy.get_site_coordination_environment": (
        "af2a4bfc06c07097bb5e25c2f4125ae57960720b9899e08b8218157522258a76"
    ),
    "SimplestChemenvStrategy._get_cn_map_cache": (
        "b4bae68c7ffff086557da959ebff689e9806fcc3482a4d850c407b92e7e3b9d9"
    ),
    "SimplestChemenvStrategy.get_site_coordination_environments_fractions": (
        "b7de94a87e0e81ecbf06852105c9166de283e55a75ca6dfb1b132a5ccf4e1d05"
    ),
    "SimplestChemenvStrategy.get_site_ce_fractions_and_neighbors": (
        "390ec70dda93befd8061e6164bc0557ceb034572b064c582e7501900b93d5570"
    ),
}


_PLANE_METHODS = {
    "collinear": "116433fa1643ba2704ae7de58ef75518587517e3e4ad3520ff898dfd994c26a0",
    "Plane.from_3points": (
        "15aa4654844c06fc290afb562111d08d88331547cd31ea03ffab15c2af7299f5"
    ),
    "Plane.__init__": (
        "6c442f11d07eb3aea7e1832f7e48ec8bfdb97adaa68489ffb043c75eca9d9836"
    ),
    "Plane.orthonormal_vectors": (
        "52a3401bffa30ea041b4f20aa189b858e4683d640f5fb3119bb3782074f853f7"
    ),
    (
        "LocalGeometryFinder."
        "coordination_geometry_symmetry_measures_separation_plane_optim"
    ): ("bdee3eb0eb544b30f42848b159ad5a681c52c47db7302a002f3aa98ad5fa37bd"),
    "LocalGeometryFinder.coordination_geometry_symmetry_measures_sepplane_optim": (
        "35fe4eb8f676b73ee6c6335f91752e5168e915d4f7ac446dc3fcc041b85df28a"
    ),
    "LocalGeometryFinder.get_coordination_symmetry_measures_optim": (
        "0ce3edc4a12a17e13bd91ddd4879daf5a107b74ccb1ef38d61b757841157021e"
    ),
}
_MAX_ORDERINGS = 1024
_OPTIMIZED_SEARCH = 2


@functools.cache
def planes_supported() -> bool:
    """Whether the upstream traversal and plane arithmetic match our search."""
    return all(_source_digest(k) == v for k, v in _PLANE_METHODS.items())


_REFERENCE_MEASURE = "csm_wcs_ctwcc"
_MEASURE_METHODS = {
    "LocalGeometryFinder.get_coordination_symmetry_measures": (
        "d0ff424d08cc595391e99dbf5bc0867db72fe4ee31cc42e4be66f0c541f03c81"
    ),
    "LocalGeometryFinder.coordination_geometry_symmetry_measures": (
        "deba7aa6097fe79c5aa9ee1a9f781298910f8bb4696eb68e82ae5d5af596d5d0"
    ),
    "LocalGeometryFinder.coordination_geometry_symmetry_measures_standard": (
        "c7429bfac521abb74eacecd324cb4d0eff3e3b969dac83672e1734d37c902cae"
    ),
    "LocalGeometryFinder._update_results_all_csms": (
        "ab08c2e4660fc9eda63bc0da95a879c45f5bbb9b56b6c3e1fdcedfd5deadef40"
    ),
    "ChemicalEnvironments.minimum_geometry": (
        "e212d7fc51785e200bb69cce3509e70991258436981eae06995909023e800654"
    ),
    "ChemicalEnvironments.add_coord_geom": (
        "7382f06c5b49f74c6ad3a35eaa3229ac310c83734c4c76d4f47e093150081daf"
    ),
}


@functools.cache
def reference_measure_supported() -> bool:
    """Whether explicit, plane and random fits already score the strategy CSM."""
    return (
        batched_supported()
        and planes_supported()
        and seeded_fallback_supported()
        and all(_source_digest(k) == v for k, v in _MEASURE_METHODS.items())
    )


_VORONOI_METHODS = {
    "DetailedVoronoiContainer.__init__": (
        "9f83f26b2a47b7a9bd0ddca0f0b083a4d2263f0b408f07c3108d9e98c40de5f0"
    ),
    "DetailedVoronoiContainer.setup_voronoi_list": (
        "3cd6becaffb93933d1e348a3d1c471264b1ce1291eb64dbae2513fa829d6af03"
    ),
    "StructureEnvironments.__init__": (
        "40cc9b366f84ab8d9bf5011d03785e57447d016cb26e1ef02cc41f5cd85713a5"
    ),
    "solid_angle": "5ae59023bb59f0a7c001fc0ebbd04f01aafd25bd7146b79205c229679e28afa2",
}


@functools.cache
def voronoi_supported() -> bool:
    """Whether the light-only Voronoi path mirrors the installed code."""
    return all(_source_digest(k) == v for k, v in _VORONOI_METHODS.items())


def _source_digest(qualname: str) -> str | None:
    target: Any = (
        chemenv_strategies
        if qualname.startswith("SimplestChemenvStrategy.")
        else finder_module
    )
    if qualname == "solid_angle":
        target = voronoi
    for part in qualname.split("."):
        target = getattr(target, part, None)
    try:
        return hashlib.sha256(inspect.getsource(target).encode()).hexdigest()
    except (OSError, TypeError):
        return None


@functools.cache
def cutoffs_supported() -> bool:
    """Whether both strategies read only the verified Voronoi cutoff sets."""
    return all(_source_digest(k) == v for k, v in _CUTOFF_METHODS.items())


@functools.cache
def seeded_fallback_supported() -> bool:
    """Whether the installed random permutation routine matches the port."""
    return (
        _source_digest(
            "LocalGeometryFinder.coordination_geometry_symmetry_measures_fallback_random"
        )
        == "336acefa5a326d484e9f56edc5c12f11ef13a0edf24c7603d236cf8c77d721fd"
    )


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
    """Create a finder with independent checks for batching and random draws."""
    finder = (
        BatchedLocalGeometryFinder if batched_supported() else RecordLocalGeometryFinder
    )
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


_SetIndex = tuple[int, int]
_CutoffPair = tuple[_SetIndex | None, _SetIndex | None]
PreferExtended = Callable[[int, list[Any], list[Any]], bool]
_SCORED_CNS = range(1, 21)  # Verified finder defaults, inclusive of CN 20.


def _cutoff_sets(
    se: Any,
    isite: int,
    settings: GeometrySettings,
    prefer_extended: PreferExtended | None,
) -> _CutoffPair:
    """Match the two strategy lookups after pymatgen initialises this site."""
    voronoi = se.voronoi
    distances = voronoi.neighbors_normalized_distances[isite]
    angles = voronoi.neighbors_normalized_angles[isite]
    mins = np.fromiter((d["min"] for d in distances), dtype=float)
    maxs = np.fromiter((a["max"] for a in angles), dtype=float)
    cutoffs = (settings.distance_cutoff_default, settings.distance_cutoff_extended)
    default, extended = np.searchsorted(mins, cutoffs, side="right") - 1
    angle = np.searchsorted(-maxs, -settings.angle_cutoff, side="right") - 1
    # Use the last matching source, as in _get_cn_map_cache. Negative indices
    # match nothing and the strategy itself will raise when it reads the site.
    matches = {
        src["idp"]: (cn, index)
        for cn, sets in se.neighbors_sets[isite].items()
        for index, neighbours in enumerate(sets)
        for src in neighbours.sources
        if src.get("origin") == "dist_ang_ac_voronoi"
        and src.get("ac") == settings.additional_condition
        and src["iap"] == angle
    }
    left, right = matches.get(default), matches.get(extended)
    # A missing or out-of-range set produces no light environment. Leave that
    # case to the ordinary post-fit selection and CrystalNN rescue.
    if (
        prefer_extended is not None
        and left is not None
        and right is not None
        and left != right
        and left[0] in _SCORED_CNS
        and right[0] in _SCORED_CNS
    ):
        sets = se.neighbors_sets[isite]
        near = sets[left[0]][left[1]].neighb_sites
        far = sets[right[0]][right[1]].neighb_sites
        if prefer_extended(isite, near, far):
            return None, right
        return left, None
    return left, right


class RecordLocalGeometryFinder(LocalGeometryFinder):
    """Give each record, neighbour set and model its own permutation stream."""

    record_seed: int = 0
    _set_key: tuple[int, int, int] = (0, 0, 0)
    _restricted_set: Any = None
    _cutoffs: GeometrySettings | None = None
    _prefer_extended: PreferExtended | None = None

    @override
    def compute_structure_environments(
        self,
        *args: Any,
        cutoffs: GeometrySettings | None = None,
        prefer_extended: PreferExtended | None = None,
        light_indices: list[int] | None = None,
        **options: Any,
    ) -> Any:
        """Restrict scoring only for EnvTok's two strategies without hints."""
        # Hints inspect each return value. Positional arguments could also
        # enable hints. Ordinary pymatgen callers always get all environments.
        if (
            cutoffs
            and not args
            and not options.get("get_from_hints")
            and "min_cn" not in options
            and "max_cn" not in options
            and cutoffs_supported()
        ):
            self._cutoffs = cutoffs
            self._prefer_extended = prefer_extended
        self._wanted: dict[int, _CutoffPair] = {}
        try:
            if light_indices is not None and cutoffs is not None:
                if (
                    self._cutoffs is not None
                    and not options
                    and not cutoffs.only_cations
                    and cutoffs.optimization == _OPTIMIZED_SEARCH
                    and not isinstance(self.structure[0].specie, Species)
                    and voronoi_supported()
                ):
                    return self._light_environments(cutoffs, light_indices)
                options.update(
                    only_cations=cutoffs.only_cations,
                    only_indices=light_indices,
                    maximum_distance_factor=cutoffs.maximum_distance_factor,
                    minimum_angle_factor=cutoffs.minimum_angle_factor,
                    voronoi_normalized_distance_tolerance=(
                        cutoffs.voronoi_normalized_distance_tolerance
                    ),
                    voronoi_normalized_angle_tolerance=(
                        cutoffs.voronoi_normalized_angle_tolerance
                    ),
                    optimization=cutoffs.optimization,
                )
            return LocalGeometryFinder.compute_structure_environments(
                self, *args, **options
            )
        finally:
            self._cutoffs = None
            self._prefer_extended = None
            self._wanted.clear()
            self._restricted_set = None

    def _light_environments(
        self, settings: GeometrySettings, indices: list[int]
    ) -> Any:
        """Build only what the two light strategies consume for uncharged sites."""
        count = len(self.structure)
        sites = sorted(set(indices).intersection(range(count)))
        self.valences = _UNDEFINED
        self.sites_map = list(range(count))
        self.struct_sites_to_irreducible_site_list_map = self.sites_map.copy()
        self.equivalent_sites = [[site] for site in self.structure]
        container: Any = LightVoronoiContainer
        self.detailed_voronoi = container(
            self.structure,
            isites=sites,
            valences=self.valences,
            maximum_distance_factor=settings.maximum_distance_factor,
            minimum_angle_factor=settings.minimum_angle_factor,
            normalized_distance_tolerance=settings.voronoi_normalized_distance_tolerance,
            normalized_angle_tolerance=settings.voronoi_normalized_angle_tolerance,
        )
        se = self._empty_environments()
        single = (
            settings.symmetry_measure_type == _REFERENCE_MEASURE
            and reference_measure_supported()
        )
        condition = settings.additional_condition
        restrict = single and condition in se.AC.ALL
        for i in sites:
            se.init_neighbors_sets(
                isite=i,
                valences=self.valences,
                additional_conditions=[condition] if restrict else None,
            )
            wanted = _cutoff_sets(se, i, settings, self._prefer_extended)
            for cn, sets in se.neighbors_sets[i].items():
                for index, neighbours in enumerate(sets):
                    if cn not in _SCORED_CNS or (cn, index) not in wanted:
                        continue
                    self._set_key = (i, cn, index)
                    if single:
                        self._restricted_set = neighbours if restrict else None
                        self._fit_reference(se, neighbours)
                    else:
                        LocalGeometryFinder.update_nb_set_environments(
                            self,
                            se,
                            i,
                            cn,
                            index,
                            neighbours,
                            optimization=settings.optimization,
                        )
        return se

    def _empty_environments(self) -> Any:
        return StructureEnvironments(
            voronoi=self.detailed_voronoi,
            valences=self.valences,
            sites_map=self.sites_map,
            equivalent_sites=self.equivalent_sites,
            ce_list=[None] * len(self.structure),
            structure=self.structure,
        )

    def _fallback_key(self) -> tuple[int, int, int]:
        # Other conditions can insert different sets of the same size ahead
        # of this one. Recover the original slot only when a fit needs an RNG.
        if self._restricted_set is not None:
            isite, cn, _ = self._set_key
            full = self._empty_environments()
            full.init_neighbors_sets(isite=isite, valences=self.valences)
            slot = full.neighbors_sets[isite][cn].index(self._restricted_set)
            self._set_key = (isite, cn, slot)
            self._restricted_set = None
        return self._set_key

    def _fit_reference(self, se: Any, neighbours: Any) -> None:
        """Store only the measure consumed by the two light strategies.

        All verified searches minimise points_wcs_ctwcc against the same model.
        Only the transient structure passed directly to the light strategies
        may omit the other five conventions. General finder calls stay complete.
        """
        isite, cn, index = self._set_key
        setup: Any = self.setup_local_geometry
        setup(isite, coords=neighbours.neighb_coordsOpt, optimization=_OPTIMIZED_SEARCH)
        neighbours.local_planes = {}
        neighbours.separations = {}
        score: Any = self.get_coordination_symmetry_measures_optim
        fits = score(nb_set=neighbours, optimization=_OPTIMIZED_SEARCH, all_csms=False)
        environments = ChemicalEnvironments()
        for symbol, fit in fits.items():
            environments.add_coord_geom(
                symbol,
                fit["csm"],
                algo=fit["algo"],
                permutation=fit["indices"],
                local2perfect_map=fit["local2perfect_map"],
                perfect2local_map=fit["perfect2local_map"],
                detailed_voronoi_index={"cn": cn, "index": index},
                other_symmetry_measures={_REFERENCE_MEASURE: fit["csm"]},
                rotation_matrix=fit["rotation_matrix"],
                scaling_factor=fit["scaling_factor"],
            )
        se.update_coordination_environments(
            isite=isite, cn=cn, nb_set=neighbours, ce=environments
        )

    @override
    def update_nb_set_environments(
        self,
        se: Any,
        isite: int,
        cn: int,
        inb_set: int,
        nb_set: Any,
        recompute: bool = False,
        optimization: int | None = None,
    ) -> Any:
        """Keep the set identity for any fallback during this fit."""
        if self._cutoffs is not None:
            if isite not in self._wanted:
                self._wanted[isite] = _cutoff_sets(
                    se, isite, self._cutoffs, self._prefer_extended
                )
            if (cn, inb_set) not in self._wanted[isite]:
                return None
        self._set_key = (isite, cn, inb_set)
        return LocalGeometryFinder.update_nb_set_environments(
            self,
            se,
            isite,
            cn,
            inb_set,
            nb_set,
            recompute=recompute,
            optimization=optimization,
        )

    @override
    def coordination_geometry_symmetry_measures_fallback_random(
        self,
        coordination_geometry: Any,
        n_random: int = 10,
        points_perfect: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Use pymatgen's scoring and maps with a local, order-independent RNG."""
        if kwargs or not seeded_fallback_supported():
            fallback: Any = (
                super().coordination_geometry_symmetry_measures_fallback_random
            )
            return fallback(coordination_geometry, n_random, points_perfect, **kwargs)
        rng = np.random.default_rng(
            [
                self.record_seed,
                *self._fallback_key(),
                *coordination_geometry.mp_symbol.encode(),
            ]
        )
        measures, permutations, local_to_model, model_to_local = [], [], [], []
        for _ in range(n_random):
            perm = rng.permutation(coordination_geometry.coordination_number)
            permutations.append(perm)
            model_to_local.append(dict(enumerate(perm)))
            local_to_model.append({p: i for i, p in enumerate(perm)})
            points = self.local_geometry.points_wcs_ctwcc(permutation=perm)
            measure = finder_module.symmetry_measure(
                points_distorted=points, points_perfect=points_perfect
            )
            measure["translation_vector"] = self.local_geometry.centroid_with_centre
            measures.append(measure)
        return (
            measures,
            permutations,
            ["APPROXIMATE_FALLBACK"] * n_random,
            local_to_model,
            model_to_local,
        )


class BatchedLocalGeometryFinder(RecordLocalGeometryFinder):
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

    def _permutations(
        self, sepplane: Any, local_plane: Any, separation_indices: Any
    ) -> npt.NDArray[np.intp] | None:
        argref_separation = sepplane.argsorted_ref_separation_perm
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
            return None

        permutations: npt.NDArray[np.intp] = separation_perm.take(
            self._ordering_array(sep_perms)
        ).take(argref_separation, axis=1)
        return permutations

    def _score(
        self, permutations: npt.NDArray[np.intp], points_perfect: Any
    ) -> tuple[list[float], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        geometry = self.local_geometry
        # points_wcs_ctwcc(permutation): the centre, then the ordered neighbours.
        distorted = np.empty((len(permutations), permutations.shape[1] + 1, 3))
        distorted[:, 0] = geometry.points_wcs_ctwcc()[0]
        distorted[:, 1:] = geometry.points_wocs_ctwcc().take(permutations, axis=0)
        perfect = np.asarray(points_perfect, dtype=np.float64)
        return symmetry_measures(distorted, perfect)

    def _plane_batches(
        self, nb_set: Any, algorithm: Any
    ) -> Iterator[npt.NDArray[np.intp]]:
        """Bound SVD workspace while preserving the order of every permutation."""
        packed: list[npt.NDArray[np.intp]] = []
        size = 0
        for plane, groups in separations(
            self.local_geometry, self.allcg, nb_set, algorithm.separation
        ):
            rows = self._permutations(algorithm, plane, groups)
            if rows is None:
                continue
            while size + len(rows) >= _MAX_ORDERINGS:
                count = _MAX_ORDERINGS - size
                packed.append(rows[:count])
                yield np.concatenate(packed)
                packed, size = [], 0
                rows = rows[count:]
            if len(rows):
                packed.append(rows)
                size += len(rows)
        if packed:
            yield np.concatenate(packed)

    @override
    def coordination_geometry_symmetry_measures_sepplane_optim(
        self,
        coordination_geometry: Any,
        points_perfect: Any = None,
        nb_set: Any = None,
        optimization: int | None = None,
    ) -> Any:
        """Return block winners only inside the verified minimum-only fit.

        The caller takes the first minimum across algorithms. Keeping the first
        minimum per consecutive block preserves ties, even across boundaries.
        Random searches still run separately for each empty algorithm.
        """
        if (
            self._cutoffs is None
            or optimization != _OPTIMIZED_SEARCH
            or self.plane_safe_permutations
            or not planes_supported()
        ):
            stock: Any = super().coordination_geometry_symmetry_measures_sepplane_optim
            return stock(coordination_geometry, points_perfect, nb_set, optimization)
        results: list[dict[str, Any]] = []
        permutations, algorithms, to_model, to_local = [], [], [], []
        for algorithm in coordination_geometry.algorithms:
            before = len(results)
            for rows in self._plane_batches(nb_set, algorithm):
                measures, scales, rotations = self._score(rows, points_perfect)
                index = np.argmin(measures)
                best = rows[index].copy()
                results.append(
                    {
                        "symmetry_measure": measures[index],
                        "scaling_factor": scales[index],
                        "rotation_matrix": rotations[index].copy(),
                        "translation_vector": self.local_geometry.centroid_with_centre,
                    }
                )
                permutations.append(best)
                algorithms.append(algorithm.algorithm_type)
                to_model.append({point: i for i, point in enumerate(best)})
                to_local.append(dict(enumerate(best)))
            if len(results) == before:
                fallback = self.coordination_geometry_symmetry_measures_fallback_random(
                    coordination_geometry, points_perfect=points_perfect
                )
                results.extend(fallback[0])
                permutations.extend(fallback[1])
                algorithms.extend(fallback[2])
                to_model.extend(fallback[3])
                to_local.extend(fallback[4])
        return results, permutations, algorithms, to_model, to_local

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
        permutations = self._permutations(sepplane, local_plane, separation_indices)
        if permutations is None:
            return [], [], [], False
        measures, scales, rotations = self._score(permutations, points_perfect)
        translation = self.local_geometry.centroid_with_centre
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

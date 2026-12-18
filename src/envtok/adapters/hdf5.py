"""Read indexed HDF5 structures and export selected configurations."""

import os
from collections.abc import Iterable, Iterator, Sequence
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from typing_extensions import override

from envtok.adapters.base import (
    Adapter,
    Locator,
    RecordOptions,
    file_fingerprint,
    make_record,
    shard_name,
    sorted_files,
)
from envtok.errors import ConfigError
from envtok.records import SourceRef, StructureRecord


def _codec() -> ModuleType:
    name = os.environ.get("ENVTOK_HDF5_CODEC", "").strip()
    if not name or name.startswith("."):
        raise ConfigError(
            "Install py-envtok[hdf5] and set ENVTOK_HDF5_CODEC to the "
            "fully qualified Python module name of your HDF5 codec"
        )
    try:
        codec = import_module(name)
    except ImportError as exc:
        raise ConfigError(
            f"Cannot import ENVTOK_HDF5_CODEC={name!r}. "
            "Check that py-envtok[hdf5] and the codec are installed."
        ) from exc
    for member in ("HDF5Structures", "write_hdf5"):
        if not callable(getattr(codec, member, None)):
            raise ConfigError(f"HDF5 codec {name!r} must provide {member}()")
    return codec


def _checked(frames: Iterable[Atoms]) -> Iterator[Atoms]:
    for frame in frames:
        if frame.constraints:
            raise ConfigError("HDF5 export does not support ASE constraints")
        yield frame


def write_hdf5(path: Path, frames: Iterable[Atoms]) -> None:
    """Write all training labels and nested provenance in their native order."""
    _codec().write_hdf5(path, _checked(frames), allow_empty=True, encode_metadata=True)


def _restore_results(frame: Atoms) -> Atoms:
    # The codec stores ASE calculator results as columns. Keep the original
    # columns and expose the standard calculator label sources to EnvTok.
    results = {k: frame.info[k] for k in ("energy", "stress") if k in frame.info}
    if "forces" in frame.arrays:
        results["forces"] = frame.arrays["forces"]
    if results:
        frame.calc = SinglePointCalculator(frame, **results)
    return frame


class HDF5Adapter(Adapter):
    """Use structure indices as locators, with one open shard per worker."""

    kind = "hdf5"

    def __init__(
        self,
        path: str | Path,
        options: RecordOptions,
        *,
        patterns: Sequence[str] = ("**/*.h5", "**/*.hdf5"),
        checksum: str = "stat",
    ) -> None:
        """Collect shards in stable order without loading any frames."""
        self.root = Path(path)
        self.options = options
        self.patterns = tuple(patterns)
        self.checksum = checksum
        self.files = {
            shard_name(p, self.root): p for p in sorted_files(self.root, patterns)
        }
        self._open: Any = None
        self._shard: str | None = None

    @override
    def spec(self) -> dict[str, Any]:
        """Serialise the reader settings without HDF5 handles."""
        return {
            "kind": self.kind,
            "path": str(self.root.resolve()),
            "options": self.options.as_dict(),
            "patterns": list(self.patterns),
            "checksum": self.checksum,
        }

    @override
    def source_fingerprint(self) -> dict[str, Any]:
        """Use the same file identity policy as the extended XYZ adapter."""
        return {
            "kind": self.kind,
            "options": self.options.as_dict(),
            "files": [
                {"shard": shard, **file_fingerprint(path, checksum=self.checksum)}
                for shard, path in self.files.items()
            ],
        }

    def _structures(self, shard: str) -> Any:
        if self._shard != shard:
            self.close()
            self._open = _codec().HDF5Structures(self.files[shard])
            self._shard = shard
        return self._open

    @override
    def close(self) -> None:
        """Release the current worker's file handle."""
        if self._open is not None:
            self._open.close()
            self._shard = self._open = None

    @override
    def locators(self) -> Iterator[Locator]:
        """Yield stable shard and frame indices."""
        ordinal = 0
        for shard in self.files:
            for index in range(len(self._structures(shard))):
                yield Locator(ordinal, shard, str(index), index)
                ordinal += 1

    @override
    def read(self, locator: Locator) -> StructureRecord:
        """Fetch a single structure without scanning the preceding frames."""
        atoms = _restore_results(self._structures(locator.shard)[int(locator.key)])
        return make_record(atoms, locator.shard, locator.key, self.options)

    @override
    def iter_records(self) -> Iterator[StructureRecord]:
        """Read contiguous blocks for sequential ingestion."""
        for shard in self.files:
            for index, frame in enumerate(self._structures(shard)):
                yield make_record(
                    _restore_results(frame), shard, str(index), self.options
                )

    @override
    def retrieve(self, refs: Sequence[SourceRef]) -> Iterator[tuple[SourceRef, Atoms]]:
        """Preserve selection order, including repeated source references."""
        for ref in refs:
            yield ref, _restore_results(self._structures(ref.shard)[int(ref.key)])

"""Codec boundary tests that also run in a minimal EnvTok installation."""

import sys
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock

import ase.io
import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from envtok import export
from envtok.adapters import adapter_from_spec, hdf5
from envtok.adapters.hdf5 import _restore_results
from envtok.config import load_config
from envtok.errors import ConfigError
from envtok.molecular import export_records, from_atoms, iter_extxyz
from envtok.molecular.cli import _export_target
from envtok.molecular.pipeline import MolecularPipeline


def test_unconfigured_codec(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENVTOK_HDF5_CODEC", raising=False)
    with pytest.raises(ConfigError, match="ENVTOK_HDF5_CODEC"):
        hdf5.write_hdf5(tmp_path / "out.h5", [])


@pytest.mark.parametrize(
    ("module", "message"),
    [("missing_hdf5_codec", "Cannot import"), ("sys", "HDF5Structures")],
)
def test_invalid_codec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, module: str, message: str
) -> None:
    monkeypatch.setenv("ENVTOK_HDF5_CODEC", module)
    with pytest.raises(ConfigError, match=message):
        hdf5.write_hdf5(tmp_path / "out.h5", [])


def test_hdf5_adapter_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    codec = Mock()
    monkeypatch.setenv("ENVTOK_HDF5_CODEC", "test_codec")
    monkeypatch.setitem(sys.modules, "test_codec", codec)

    class Shard(list[Atoms]):
        def close(self) -> None:
            codec.close()

    shard = Shard()
    codec.HDF5Structures.return_value = shard

    def save(
        path: Path, images: list[Atoms], *, allow_empty: bool, encode_metadata: bool
    ) -> None:
        assert allow_empty
        assert encode_metadata
        shard.extend(images)
        path.touch()

    codec.write_hdf5.side_effect = save
    path = tmp_path / "source.hdf5"
    first = Atoms("H", info={"total_charge": 0, "spin_multiplicity": 2, "energy": -1.0})
    first.arrays["forces"] = np.zeros((1, 3))
    second = Atoms("He", info={"total_charge": 0, "spin_multiplicity": 1})
    export_records(from_atoms([first, second], label_namespace="test"), path)
    config = load_config(
        {
            "schema_version": 1,
            "source": {"adapter": "hdf5", "path": str(path), "revision": "test"},
            "output": {"format": "hdf5"},
        }
    )
    original = config.corpus_object().adapter
    adapter = adapter_from_spec(original.spec())
    assert adapter.source_fingerprint() == original.source_fingerprint()
    locators = list(adapter.locators())
    assert len(locators) == 2
    assert adapter.read(locators[0]).atoms.get_potential_energy() == -1.0
    records = list(iter_extxyz(path, label_namespace="test"))
    assert len(records) == 2
    refs = [record.record.source_ref for record in reversed(records)]
    assert [len(atoms) for _, atoms in adapter.retrieve(refs)] == [1, 1]
    adapter.close()
    codec.close.assert_called_once()
    first.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ConfigError, match="constraints"):
        hdf5.write_hdf5(tmp_path / "out.h5", [first])


def test_molecular_format_request(tmp_path: Path) -> None:
    pipeline = Mock(spec=MolecularPipeline)
    pipeline.directory = tmp_path
    arguments = Namespace(output=None, format="hdf5")
    assert _export_target(arguments, pipeline) == tmp_path / "subset.h5"
    arguments.format = "extxyz"
    assert _export_target(arguments, pipeline) == tmp_path / "subset.extxyz"
    arguments.output = tmp_path / "conflict.h5"
    with pytest.raises(ConfigError, match="suffix"):
        _export_target(arguments, pipeline)


def test_export_does_not_duplicate_mirrored_ase_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selected = Mock()
    selected.classes.token_cache.adapter.return_value = Mock(spec=hdf5.HDF5Adapter)
    frame = Atoms("Si", cell=np.eye(3), pbc=True)
    frame.info.update(energy=-1.0, stress=np.arange(6.0))
    frame.arrays["forces"] = np.ones((1, 3))
    monkeypatch.setattr(
        export,
        "selected_structures",
        Mock(side_effect=lambda *_args, **_kwargs: [_restore_results(frame.copy())]),
    )
    writer = Mock(side_effect=lambda path, _images: path.touch())
    monkeypatch.setattr(export, "write_hdf5", writer)
    export.export_structures(selected, tmp_path / "selected.h5", format="hdf5")
    writer.assert_called_once()
    path = export.export_structures(selected, tmp_path / "selected.extxyz")
    atoms = ase.io.read(path)
    assert isinstance(atoms, Atoms)
    assert atoms.get_potential_energy() == -1.0
    np.testing.assert_array_equal(atoms.get_forces(), frame.arrays["forces"])
    np.testing.assert_array_equal(atoms.get_stress(), frame.info["stress"])

import hashlib
import tarfile
from pathlib import Path

import pytest

from vouch.download import download_model


@pytest.fixture
def release(tmp_path: Path) -> tuple[str, str]:
    source = tmp_path / "source"
    source.mkdir()
    for name in ("policy.json", "vouch.json", "model.onnx"):
        (source / name).write_text(name)
    archive = tmp_path / "model.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for path in source.iterdir():
            tar.add(path, path.name)
    return archive.as_uri(), hashlib.sha256(archive.read_bytes()).hexdigest()


def test_installs_every_file_and_leaves_nothing_else(
    tmp_path: Path, release: tuple[str, str]
) -> None:
    target = tmp_path / "model"
    assert download_model(target, *release)
    assert sorted(p.name for p in target.iterdir()) == ["model.onnx", "policy.json", "vouch.json"]


def test_wrong_checksum_installs_nothing(tmp_path: Path, release: tuple[str, str]) -> None:
    with pytest.raises(RuntimeError, match="checksum"):
        download_model(tmp_path / "model", release[0], "0" * 64)
    assert list((tmp_path / "model").iterdir()) == []


def test_existing_model_is_never_replaced(tmp_path: Path, release: tuple[str, str]) -> None:
    (tmp_path / "policy.json").write_text("mine")
    assert not download_model(tmp_path, *release)
    assert (tmp_path / "policy.json").read_text() == "mine"

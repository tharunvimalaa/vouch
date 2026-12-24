"""Fetch the trained model from the GitHub release."""

import hashlib
import logging
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)
MODEL_URL = "https://github.com/tharunvimalaa/vouch/releases/download/v0.1.0/vouch-model.tar.gz"
MODEL_SHA256 = "13864e225c90e37ef5d512aef75d96d85a926f242bd956e4c4b1fca143feaa9e"


def download_model(target: Path, url: str = MODEL_URL, sha256: str = MODEL_SHA256) -> bool:
    """Install the released model in ``target`` unless a model is there. True if downloaded."""
    if (target / "policy.json").exists():
        log.info("%s already has a model; nothing downloaded", target)
        return False
    target.mkdir(parents=True, exist_ok=True)
    log.info("downloading the model (415 MB) from %s", url)
    with tempfile.TemporaryDirectory(dir=target) as folder:
        archive, unpacked = Path(folder) / "model.tar.gz", Path(folder) / "unpacked"
        digest = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=60) as response, archive.open("wb") as out:
            while chunk := response.read(1 << 20):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != sha256:
            raise RuntimeError("the downloaded model does not match its checksum")
        with tarfile.open(archive) as tar:
            tar.extractall(unpacked, filter="data")
        # policy.json goes last: its presence marks a complete model.
        for path in sorted(unpacked.iterdir(), key=lambda p: p.name == "policy.json"):
            shutil.move(path, target / path.name)
    log.info("model ready in %s", target)
    return True

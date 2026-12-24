"""Pack the served model for a GitHub release and print its checksum for vouch/download.py."""

import hashlib
import tarfile
from pathlib import Path

from vouch.config import Settings

FILES = (
    "model.onnx",
    "policy.json",
    "vouch.json",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
)


def main() -> None:
    settings = Settings()
    out = settings.artifacts_dir / "release" / "vouch-model.tar.gz"
    out.parent.mkdir(exist_ok=True)

    def anonymous(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        info.mode = 0o644
        return info

    with tarfile.open(out, "w:gz", compresslevel=6) as tar:
        for name in FILES:
            tar.add(settings.model_dir / name, name, filter=anonymous)
        for path in (Path("docs/MODEL_CARD.md"), Path("NOTICE.md"), Path("LICENSE")):
            tar.add(path, path.name, filter=anonymous)
    print(f"{out} {out.stat().st_size / 1e6:.0f} MB")
    print(hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()

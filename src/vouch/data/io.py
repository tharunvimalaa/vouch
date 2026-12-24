import json
from pathlib import Path

from vouch.data.schema import Document


def load_processed(data_dir: Path) -> tuple[dict[str, Document], dict[str, list[str]]]:
    path = data_dir / "processed" / "documents.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/prepare_data.py first")
    with path.open() as handle:
        docs = [Document.from_json(json.loads(line)) for line in handle]
    splits = json.loads((data_dir / "processed" / "splits.json").read_text())
    return {d.id: d for d in docs}, splits

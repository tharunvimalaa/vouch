"""Load CORD v2 (CC BY 4.0, https://github.com/clovaai/cord), validate and split it."""

import hashlib
import io
import json
import logging
import random
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from PIL import Image

from vouch.config import LABEL_TO_ID
from vouch.data.records import posting_record
from vouch.data.schema import Document, Word

log = logging.getLogger(__name__)
REPO = "https://huggingface.co/datasets/naver-clova-ix/cord-v2/resolve/main/data/"
FILES = (
    "train-00000-of-00004-b4aaeceff1d90ecb.parquet",
    "train-00001-of-00004-7dbbe248962764c5.parquet",
    "train-00002-of-00004-688fe1305a55e5cc.parquet",
    "train-00003-of-00004-2d0cd200555ed7fd.parquet",
    "validation-00000-of-00001-cc3c5779fe22e8ca.parquet",
    "test-00000-of-00001-9c204eb3f4e11791.parquet",
)


def download(raw_dir: Path) -> None:
    from urllib.request import urlopen

    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = raw_dir / name
        if target.exists() and target.stat().st_size:
            continue
        log.info("downloading %s", name)
        partial = target.with_suffix(".part")
        with urlopen(REPO + name, timeout=120) as response, partial.open("wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
        partial.rename(target)


def parse_annotation(annotation: dict[str, Any], width: int, height: int) -> list[Word]:
    words = []
    for line_id, line in enumerate(annotation["valid_line"]):
        category = line["category"]
        for raw in line["words"]:
            quad, text = raw["quad"], str(raw["text"]).strip()
            if not text:
                continue
            xs = [quad[f"x{i}"] for i in range(1, 5)]
            ys = [quad[f"y{i}"] for i in range(1, 5)]
            box = (
                float(max(0, min(xs))),
                float(max(0, min(ys))),
                float(min(width, max(xs))),
                float(min(height, max(ys))),
            )
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            # is_key words are printed captions ("TOTAL"), not values.
            label = category if not raw["is_key"] and category in LABEL_TO_ID else "O"
            words.append(Word(text, box, 1.0, label, line_id))
    return words


def load(raw_dir: Path, image_dir: Path) -> tuple[list[Document], dict[str, Any]]:
    """Parse every parquet file, write images to ``image_dir`` and return a quality report."""
    image_dir.mkdir(parents=True, exist_ok=True)
    docs: list[Document] = []
    seen: dict[str, str] = {}
    report: dict[str, Any] = {"duplicates_dropped": [], "empty_dropped": [], "no_total": 0}
    for name in FILES:
        split = name.split("-")[0]
        rows = pq.read_table(raw_dir / name).to_pylist()
        for index, row in enumerate(rows):
            raw = row["image"]["bytes"]
            doc_id = f"{split}-{name.split('-')[1]}-{index:04d}"
            digest = hashlib.sha256(raw).hexdigest()
            if digest in seen:  # identical images must not sit on both sides of a split
                report["duplicates_dropped"].append([doc_id, seen[digest]])
                continue
            seen[digest] = doc_id
            image = Image.open(io.BytesIO(raw))  # header only; no need to decode pixels
            words = parse_annotation(json.loads(row["ground_truth"]), *image.size)
            if not words:
                report["empty_dropped"].append(doc_id)
                continue
            (image_dir / f"{doc_id}.png").write_bytes(raw)
            record = posting_record(words)
            report["no_total"] += not record["total.total_price"]
            docs.append(Document(doc_id, split, *image.size, words, record))
    report["documents"] = len(docs)
    return docs, report


def make_splits(docs: list[Document], seed: int) -> dict[str, list[str]]:
    """fit/dev from CORD train; the certification pool never touches training."""
    train = sorted(d.id for d in docs if d.split == "train")
    random.Random(seed).shuffle(train)
    fit, dev, held = train[:550], train[550:600], train[600:]
    validation = sorted(d.id for d in docs if d.split == "validation")
    test = sorted(d.id for d in docs if d.split == "test")
    pool = held + validation + test
    random.Random(seed + 1).shuffle(pool)
    return {"fit": fit, "dev": dev, "score_fit": pool[:100], "pool": pool[100:], "test": test}

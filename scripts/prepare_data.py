"""Download CORD, validate it, run OCR on every image and write data/processed."""

import argparse
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

from vouch.config import Settings
from vouch.data import cord
from vouch.data.schema import Word
from vouch.ocr.align import align
from vouch.ocr.engine import OcrEngine

_engine: OcrEngine | None = None


def ocr_one(path: str) -> list[Word]:
    global _engine
    _engine = _engine or OcrEngine(threads=2)
    return _engine.read(Image.open(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = Settings()
    out: Path = settings.data_dir / "processed"

    cord.download(settings.data_dir / "raw")
    docs, report = cord.load(settings.data_dir / "raw", out / "images")
    logging.info("loaded %d documents; OCR starting", len(docs))
    # One file per receipt, so an interrupted run resumes where it stopped.
    cache = out / "ocr"
    cache.mkdir(exist_ok=True)
    todo = [d for d in docs if not (cache / f"{d.id}.json").exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        results = pool.map(ocr_one, [str(out / "images" / f"{d.id}.png") for d in todo])
        for i, (doc, words) in enumerate(zip(todo, results, strict=True), 1):
            (cache / f"{doc.id}.json").write_text(json.dumps([vars(w) for w in words]))
            if i % 100 == 0:
                logging.info("OCR %d/%d", i, len(todo))
    for doc in docs:
        stored = json.loads((cache / f"{doc.id}.json").read_text())
        doc.ocr_words = align([Word(**{**w, "box": tuple(w["box"])}) for w in stored], doc.words)
    report["ocr_no_words"] = sum(not d.ocr_words for d in docs)

    with (out / "documents.jsonl").open("w") as handle:
        for doc in docs:
            handle.write(json.dumps(doc.to_json()) + "\n")
    (out / "splits.json").write_text(json.dumps(cord.make_splits(docs, settings.seed)))
    results = settings.results_dir
    results.mkdir(parents=True, exist_ok=True)
    (results / "data_report.json").write_text(json.dumps(report, indent=2))
    logging.info("done: %s", {k: v for k, v in report.items() if not isinstance(v, list)})


if __name__ == "__main__":
    main()

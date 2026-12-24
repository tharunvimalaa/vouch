"""Pick the OCR input size: share of annotated amounts read exactly, against time per image.

Uses CORD training receipts only, so the choice does not touch any evaluation document.
"""

import json
import time
from concurrent.futures import ProcessPoolExecutor

import pyarrow.parquet as pq
from PIL import Image

from vouch.config import Settings
from vouch.data.cord import FILES, parse_annotation
from vouch.data.records import posting_record, records_match
from vouch.ocr.align import align
from vouch.ocr.engine import OcrEngine

SIZES = (960, 1280, 1600, 0)
_engine: OcrEngine | None = None


def read(job: tuple[bytes, str, int]) -> tuple[float, bool]:
    global _engine
    _engine = _engine or OcrEngine(threads=2, max_side=0)
    raw, annotation, size = job
    import io

    image = Image.open(io.BytesIO(raw)).convert("RGB")
    gold = parse_annotation(json.loads(annotation), *image.size)
    _engine.max_side = size
    started = time.perf_counter()
    words = _engine.read(image)
    seconds = time.perf_counter() - started
    return seconds, records_match(posting_record(gold), posting_record(align(words, gold)))


def main() -> None:
    settings = Settings()
    table = pq.ParquetFile(settings.data_dir / "raw" / FILES[0])
    rows = next(table.iter_batches(batch_size=32)).to_pylist()
    results = []
    with ProcessPoolExecutor(4) as pool:
        for size in SIZES:
            jobs = [(r["image"]["bytes"], r["ground_truth"], size) for r in rows]
            out = list(pool.map(read, jobs))
            results.append(
                {
                    "max_side": size or "original",
                    "mean_seconds": sum(s for s, _ in out) / len(out),
                    "records_readable": sum(ok for _, ok in out) / len(out),
                }
            )
            print(results[-1], flush=True)
    settings.results_dir.mkdir(parents=True, exist_ok=True)
    (settings.results_dir / "ocr_resolution.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

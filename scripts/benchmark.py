"""Latency, memory, size and accuracy of each inference backend, one document at a time.

Each backend runs in its own process so that peak memory is not shared. Run with the machine
otherwise idle; other load inflates every number.
"""

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from vouch.config import Settings
from vouch.data.io import load_processed
from vouch.evaluation import extract_all, wrong_records
from vouch.models.tagger import TokenTagger

BACKENDS = ("torch-cpu", "torch-mps", "onnx", "onnx-int8")
FILES = {"onnx": "model.onnx", "onnx-int8": "model.int8.onnx"}


def measure(name: str) -> dict[str, object]:
    settings = Settings()
    docs, splits = load_processed(settings.data_dir)
    pool = [docs[i] for i in splits["pool"]]
    torch_backend = name.startswith("torch")
    tagger = TokenTagger(
        settings.model_dir,
        backend="torch" if torch_backend else name,
        device=name.split("-")[1] if torch_backend else "cpu",
    )
    for doc in pool[:5]:  # warm-up
        tagger.predict(doc.ocr_words, doc.width, doc.height)
    times, probs = [], []
    for doc in pool:
        started = time.perf_counter()
        probs.append(tagger.predict(doc.ocr_words, doc.width, doc.height))
        times.append((time.perf_counter() - started) * 1000)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    items = extract_all(pool, probs, "ocr")
    file = settings.model_dir / FILES.get(name, "model.safetensors")
    return {
        "backend": name,
        "p50_ms": float(np.median(times)),
        "p95_ms": float(np.quantile(times, 0.95)),
        "peak_rss_mb": peak / (1024**2 if sys.platform == "darwin" else 1024),
        "file_mb": file.stat().st_size / 1e6,
        "record_accuracy": float(1 - wrong_records(pool, items).mean()),
        "documents": len(pool),
    }


def measure_requests(count: int = 40) -> dict[str, float]:
    """Whole request as served (OCR, extraction, decision), without HTTP or image decoding."""
    import tempfile

    from PIL import Image

    from vouch.serving.pipeline import Pipeline
    from vouch.serving.store import Store

    settings = Settings()
    _, splits = load_processed(settings.data_dir)
    folder = settings.data_dir / "processed" / "images"
    ocr, extract = [], []
    with tempfile.TemporaryDirectory() as store:
        pipeline = Pipeline(settings, Store(Path(store)))
        for i, doc_id in enumerate(splits["pool"][: count + 2]):
            image = Image.open(folder / f"{doc_id}.png").convert("RGB")
            timing = pipeline.process(image)[1]["timing_ms"]
            if i >= 2:  # warm-up
                ocr.append(timing["ocr"])
                extract.append(timing["extract"])
    total = np.add(ocr, extract)
    return {
        "documents": count,
        "ocr_p50_ms": float(np.median(ocr)),
        "extract_p50_ms": float(np.median(extract)),
        "total_p50_ms": float(np.median(total)),
        "total_p95_ms": float(np.quantile(total, 0.95)),
    }


def serve_until(start: float, seconds: float, threads: int) -> dict[str, float]:
    """One service worker reading different receipts back to back from ``start`` on."""
    import tempfile

    os.environ["VOUCH_OCR_THREADS"] = str(threads)
    import torch
    from PIL import Image

    from vouch.serving.pipeline import Pipeline
    from vouch.serving.store import Store

    torch.set_num_threads(threads)
    settings = Settings()
    _, splits = load_processed(settings.data_dir)
    folder = settings.data_dir / "processed" / "images"
    offset = os.getpid() % 100
    images = [
        Image.open(folder / f"{i}.png").convert("RGB") for i in splits["pool"][offset : offset + 25]
    ]
    done = 0
    with tempfile.TemporaryDirectory() as store:
        pipeline = Pipeline(settings, Store(Path(store)))
        pipeline.process(images[0])
        late = time.time() > start
        time.sleep(max(0.0, start - time.time()))
        while time.time() < start + seconds:
            pipeline.process(images[done % len(images)])
            done += 1
        took = time.time() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "receipts": done,
        "seconds": took,
        "started_late": late,
        "peak_rss_mb": peak / (1024**2 if sys.platform == "darwin" else 1024),
    }


def measure_throughput(seconds: float = 12) -> list[dict[str, float]]:
    rows = []
    for workers in (1, 2, 4):
        threads = max(1, (os.cpu_count() or 4) // workers)
        start = time.time() + 10 + 3 * workers
        command = [sys.executable, __file__, "--worker", str(start), str(seconds), str(threads)]
        running = [
            subprocess.Popen(command, stdout=subprocess.PIPE, text=True) for _ in range(workers)
        ]
        outs = [json.loads(p.communicate()[0].strip().splitlines()[-1]) for p in running]
        if any(o["started_late"] for o in outs):
            raise RuntimeError("a worker was not ready in time; the measurement is not valid")
        rows.append(
            {
                "workers": workers,
                "threads_per_worker": threads,
                "receipts_per_second": sum(o["receipts"] / o["seconds"] for o in outs),
                "peak_rss_mb_per_worker": max(o["peak_rss_mb"] for o in outs),
            }
        )
        print(rows[-1], flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS)
    parser.add_argument("--worker", nargs=3, type=float, metavar=("START", "SECONDS", "THREADS"))
    args = parser.parse_args()
    if args.worker:
        start, seconds, threads = args.worker
        print(json.dumps(serve_until(start, seconds, int(threads))))
        return
    if args.backend:
        print(json.dumps(measure(args.backend)))
        return
    import torch

    rows = []
    for name in BACKENDS:
        if name == "torch-mps" and not torch.backends.mps.is_available():
            continue
        command = [sys.executable, __file__, "--backend", name]
        out = subprocess.run(command, check=True, capture_output=True, text=True).stdout
        rows.append(json.loads(out.strip().splitlines()[-1]))
        print(rows[-1], flush=True)
    requests = measure_requests()
    print(requests)
    machine = f"{platform.system()} {platform.machine()}"
    result = {
        "machine": machine,
        "rows": rows,
        "requests": requests,
        "throughput": measure_throughput(),
    }
    (Settings().results_dir / "latency.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

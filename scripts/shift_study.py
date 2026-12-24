"""Does the certificate survive bad photos?

Every pool receipt is degraded, re-read by OCR and re-extracted. For each resplit the
threshold is certified on 200 *clean* receipts and measured on 100 *degraded* ones, then
certified again on degraded receipts to test whether recalibration repairs it.
"""

import argparse
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from PIL import Image

from vouch.config import Settings
from vouch.data.corruptions import CORRUPTIONS
from vouch.data.io import load_processed
from vouch.data.schema import Document, Word
from vouch.evaluation import binomial_ci, extract_all, policy_row, predict_all, wrong_records
from vouch.models.tagger import TokenTagger
from vouch.models.train import pick_device
from vouch.ocr.engine import OcrEngine
from vouch.risk.control import certify, evaluate
from vouch.risk.score import StumpScore, cross_fitted_scores

DELTA, CALIB, REPEATS = 0.10, 200, 200
_engine: OcrEngine | None = None


def degrade_and_read(job: tuple[str, str]) -> tuple[int, int, list[dict]]:
    global _engine
    _engine = _engine or OcrEngine(threads=2)
    path, name = job
    image = CORRUPTIONS[name](Image.open(path).convert("RGB"))
    return image.width, image.height, [vars(w) for w in _engine.read(image)]


def degraded_documents(docs: list[Document], name: str, settings: Settings) -> list[Document]:
    cache = settings.data_dir / "processed" / "shift" / f"{name}.json"
    if cache.exists():
        stored = json.loads(cache.read_text())
    else:
        images = settings.data_dir / "processed" / "images"
        jobs = [(str(images / f"{d.id}.png"), name) for d in docs]
        with ProcessPoolExecutor(4) as executor:
            results = list(executor.map(degrade_and_read, jobs))
        stored = {d.id: r for d, r in zip(docs, results, strict=True)}
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(stored))
    out = []
    for doc in docs:
        width, height, words = stored[doc.id]
        ocr = [Word(**{**w, "box": tuple(w["box"])}) for w in words]
        out.append(replace(doc, width=width, height=height, ocr_words=ocr))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ocr-only", action="store_true", help="fill the OCR cache and stop")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    settings = Settings()
    docs, splits = load_processed(settings.data_dir)
    fit, pool = ([docs[i] for i in splits[k]] for k in ("score_fit", "pool"))
    if args.ocr_only:
        for name in CORRUPTIONS:
            degraded_documents(pool, name, settings)
            logging.info("read %s", name)
        return

    tagger = TokenTagger(settings.artifacts_dir / "runs" / "full-0", device=pick_device())
    fit_items = extract_all(fit, predict_all(tagger, fit), "ocr")
    fit_wrong = wrong_records(fit, fit_items)
    model, reference = (
        StumpScore().fit(fit_items, fit_wrong),
        cross_fitted_scores(fit_items, fit_wrong),
    )

    data, stored = {}, {}
    for name in ("clean", *CORRUPTIONS):
        shifted = pool if name == "clean" else degraded_documents(pool, name, settings)
        items = extract_all(shifted, predict_all(tagger, shifted), "ocr")
        scores, wrong = model.score(items), wrong_records(shifted, items)
        data[name] = (scores, wrong)
        for key in ("mean_ocr_conf", "min_field_ocr_conf"):  # for scripts/drift_study.py
            stored[f"{name}/{key}"] = np.array([e.signals[key] for e in items])
        stored[f"{name}/score"], stored[f"{name}/wrong"] = scores, wrong
    np.savez(settings.results_dir / "shift_signals.npz", **stored)

    rng = np.random.default_rng(11)
    orders = [rng.permutation(len(pool)) for _ in range(REPEATS)]
    clean_scores, clean_wrong = data["clean"]
    report = []
    for alpha in (0.05, 0.10):
        shipped = certify(clean_scores, clean_wrong, reference, alpha, DELTA, fit_wrong).threshold
        for name, (scores, wrong) in data.items():
            counts = np.zeros(4)
            for order in orders:
                calib, held = order[:CALIB], order[CALIB:]
                clean = certify(
                    clean_scores[calib], clean_wrong[calib], reference, alpha, DELTA, fit_wrong
                )
                again = certify(scores[calib], wrong[calib], reference, alpha, DELTA, fit_wrong)
                for i, chosen in enumerate((clean, again)):
                    out = evaluate(scores[held], wrong[held], chosen.threshold)
                    counts[2 * i : 2 * i + 2] += (out.accepted, out.errors)
            total = REPEATS * (len(pool) - CALIB)
            report.append(
                {
                    "alpha": alpha,
                    "condition": name,
                    "accuracy": float(1 - wrong.mean()),
                    "accuracy_ci": binomial_ci(int((~wrong).sum()), len(wrong)),
                    "shipped": policy_row("Vouch", scores, wrong, shipped),
                    "coverage": counts[0] / total,
                    "pooled_risk": counts[1] / max(counts[0], 1),
                    "recalibrated_coverage": counts[2] / total,
                    "recalibrated_pooled_risk": counts[3] / max(counts[2], 1),
                }
            )
    path = settings.results_dir / "shift.json"
    path.write_text(json.dumps({"delta": DELTA, "repeats": REPEATS, "rows": report}, indent=2))


if __name__ == "__main__":
    main()

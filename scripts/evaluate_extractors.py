"""Compare extractors on the official CORD test set, from OCR words and from gold words."""

import argparse
import json
import logging
from typing import Any

import numpy as np

from vouch.config import POSTING_FIELDS, Settings
from vouch.data.io import load_processed
from vouch.evaluation import bootstrap_ci, extract_all, field_metrics, predict_all, wrong_records
from vouch.models.baselines import BoostedExtractor, RulesExtractor
from vouch.models.tagger import Extractor, TokenTagger
from vouch.models.train import pick_device


def compare_paired(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Accuracy on the 398 receipts no extractor was trained on, averaged over seeds, and its
    paired difference from the full model. Intervals resample receipts."""
    models = {r["model"] for r in rows}
    means = {m: np.mean([r["right"] for r in rows if r["model"] == m], axis=0) for m in models}
    out = {}
    for name, values in sorted(means.items()):
        out[name] = {
            "receipts": len(values),
            "accuracy": float(values.mean()),
            "ci": bootstrap_ci(values),
            "full_minus_this": float((means["full"] - values).mean()),
            "difference_ci": bootstrap_ci(means["full"] - values),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", help="models to re-run; other results are kept")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    settings = Settings()
    docs, splits = load_processed(settings.data_dir)
    test = [docs[i] for i in splits["test"]]
    fit = [docs[i] for i in splits["fit"]]

    candidates: list[tuple[str, int, Extractor]] = [("rules", 0, RulesExtractor())]
    # Fitting is deterministic (no subsampling), so more seeds would repeat the same model.
    if not args.only or "boosted_trees" in args.only:
        candidates.append(("boosted_trees", 0, BoostedExtractor().fit(fit)))
    for path in sorted((settings.artifacts_dir / "runs").glob("*-*")):
        if (path / "vouch.json").exists():
            variant, seed = path.name.rsplit("-", 1)
            if args.only and variant not in args.only:
                continue
            candidates.append((variant, int(seed), TokenTagger(path, device=pick_device())))

    unseen = [docs[i] for i in splits["score_fit"] + splits["pool"]]
    rows = []
    for name, seed, extractor in candidates:
        items = extract_all(unseen, predict_all(extractor, unseen), "ocr")
        right = ~wrong_records(unseen, items)
        rows.append({"model": name, "seed": seed, "words": "unseen", "right": right.tolist()})
        for source in ("ocr", "gold"):
            items = extract_all(test, predict_all(extractor, test, source), source)
            wrong = wrong_records(test, items)
            rows.append(
                {
                    "model": name,
                    "seed": seed,
                    "words": source,
                    **field_metrics(test, items),
                    "record_accuracy": float(1 - wrong.mean()),
                    "record_accuracy_ci": bootstrap_ci((~wrong).astype(float)),
                    "per_field_f1": {
                        f: field_metrics(test, items, [f])["f1"] for f in POSTING_FIELDS
                    },
                }
            )
            logging.info(
                "%s-%d %s f1=%.3f record=%.3f",
                name,
                seed,
                source,
                rows[-1]["f1"],
                rows[-1]["record_accuracy"],
            )

    # Ceiling: perfect labels on OCR words. What remains is OCR error alone.
    from vouch.config import LABEL_TO_ID, LABELS

    oracle = []
    for doc in test:
        probs = np.zeros((len(doc.ocr_words), len(LABELS)))
        for i, word in enumerate(doc.ocr_words):
            probs[i, LABEL_TO_ID[word.label]] = 1.0
        oracle.append(probs)
    items = extract_all(test, oracle, "ocr")
    rows.append(
        {
            "model": "oracle_labels",
            "seed": 0,
            "words": "ocr",
            **field_metrics(test, items),
            "record_accuracy": float(1 - wrong_records(test, items).mean()),
        }
    )
    logging.info("oracle labels on OCR words: record=%.3f", rows[-1]["record_accuracy"])
    path = settings.results_dir / "extractors.json"
    if not args.only:
        paired = compare_paired([r for r in rows if r["words"] == "unseen"])
        (settings.results_dir / "extractors_paired.json").write_text(json.dumps(paired, indent=2))
    if args.only:
        done = {row["model"] for row in rows}
        rows += [r for r in json.loads(path.read_text()) if r["model"] not in done]
    path.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

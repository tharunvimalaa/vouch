"""Role-swapped confirmation of the frozen method. The plan is docs/CONFIRMATION_PLAN.md.

``confirm.json`` is the planned analysis, which failed. ``confirm_followup.json`` repeats it with
the test order chosen afterwards in rule_study.py, and is not a confirmation.
"""

import argparse
import json
import logging
import random

import numpy as np

from vouch.config import Settings
from vouch.data.io import load_processed
from vouch.data.schema import Document
from vouch.evaluation import (
    confidence,
    extract_all,
    policy_row,
    predict_all,
    sums_agree,
    wrong_records,
)
from vouch.models.baselines import BoostedExtractor
from vouch.models.tagger import Extractor, TokenTagger
from vouch.models.train import TrainConfig, pick_device, train
from vouch.risk.control import certify, evaluate, select_threshold
from vouch.risk.score import StumpScore, cross_fitted_scores

SEEDS, DELTA, ALPHAS = (0, 1, 2), 0.10, (0.05, 0.10)


def roles(docs: dict[str, Document], splits: dict[str, list[str]]) -> dict[str, list[Document]]:
    rng = random.Random(2026)
    train_ids = sorted(splits["pool"] + splits["score_fit"])
    fresh = sorted(splits["fit"] + splits["dev"])
    rng.shuffle(train_ids)
    rng.shuffle(fresh)
    parts = {
        "fit": train_ids[:-48],
        "dev": train_ids[-48:],
        "score_fit": fresh[:100],
        "calib": fresh[100:400],
        "test": fresh[400:],
    }
    return {k: [docs[i] for i in v] for k, v in parts.items()}


def policies(
    extractor: Extractor, parts: dict[str, list[Document]], follow_up: bool
) -> dict[str, object]:
    items, wrong = {}, {}
    for k in ("score_fit", "calib", "test"):
        items[k] = extract_all(parts[k], predict_all(extractor, parts[k]), "ocr")
        wrong[k] = wrong_records(parts[k], items[k])
    stumps = StumpScore().fit(items["score_fit"], wrong["score_fit"])
    vouch = {k: stumps.score(items[k]) for k in ("calib", "test")}
    plain = {k: confidence(items[k]) for k in items}
    reference = cross_fitted_scores(items["score_fit"], wrong["score_fit"])

    fit_wrong = wrong["score_fit"] if follow_up else None  # None is the frozen rule
    test = wrong["test"]
    rows = [policy_row("post everything", np.ones(len(test)), test, 0.0)]
    rows += [policy_row(f"confidence > {t}", plain["test"], test, t) for t in (0.90, 0.95, 0.99)]
    rows.append(policy_row("arithmetic agrees", sums_agree(items["test"]), test, 0.5))
    for alpha in ALPHAS:
        observed = select_threshold(vouch["calib"], wrong["calib"], alpha, DELTA, "empirical")
        on_plain = certify(
            plain["calib"], wrong["calib"], plain["score_fit"], alpha, DELTA, fit_wrong
        )
        on_vouch = certify(vouch["calib"], wrong["calib"], reference, alpha, DELTA, fit_wrong)
        for name, chosen, scores in (
            ("observed error under limit", observed, vouch["test"]),
            ("certified confidence", on_plain, plain["test"]),
            ("Vouch", on_vouch, vouch["test"]),
        ):
            rows.append({"alpha": alpha, **policy_row(name, scores, test, chosen.threshold)})
    both = np.concatenate([wrong["calib"], test])
    size = len(wrong["calib"])
    return {
        "policies": rows,
        "resplits": {
            "Vouch": resplit(
                np.concatenate([vouch[k] for k in ("calib", "test")]),
                both,
                reference,
                fit_wrong,
                size,
            ),
            "confidence": resplit(
                np.concatenate([plain[k] for k in ("calib", "test")]),
                both,
                plain["score_fit"],
                fit_wrong,
                size,
            ),
        },
    }


def resplit(
    scores: np.ndarray,
    wrong: np.ndarray,
    reference: np.ndarray,
    reference_wrong: np.ndarray | None,
    size: int,
) -> list[dict[str, float]]:
    """How much of the single split's result was luck? Redraw calibration and test 300 times."""
    rng = np.random.default_rng(7)
    orders = [rng.permutation(len(scores)) for _ in range(300)]
    rows = []
    for alpha in ALPHAS:
        coverage, posted, errors = [], 0, 0
        for order in orders:
            c, h = order[:size], order[size:]
            chosen = certify(scores[c], wrong[c], reference, alpha, DELTA, reference_wrong)
            out = evaluate(scores[h], wrong[h], chosen.threshold)
            coverage.append(out.coverage)
            posted += out.accepted
            errors += out.errors
        rows.append(
            {
                "alpha": alpha,
                "coverage": float(np.mean(coverage)),
                "nothing": float(np.mean(np.array(coverage) == 0)),
                "pooled_risk": errors / posted if posted else 0.0,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    settings = Settings()
    parts = roles(*load_processed(settings.data_dir))
    folder = settings.artifacts_dir / "confirm"
    for seed in SEEDS:
        if not (folder / f"seed-{seed}" / "vouch.json").exists():
            config = TrainConfig(name="confirm", seed=seed, epochs=8, batch_size=16)
            train(config, parts["fit"], parts["dev"], folder / f"seed-{seed}")
    if args.train_only:
        return
    extractors: dict[str, Extractor] = {
        "boosted_trees": BoostedExtractor().fit(parts["fit"]),
        **{f"seed_{s}": TokenTagger(folder / f"seed-{s}", device=pick_device()) for s in SEEDS},
    }
    for name, follow_up in (("confirm.json", False), ("confirm_followup.json", True)):
        report = {
            "delta": DELTA,
            "sizes": {k: len(v) for k, v in parts.items()},
            **{k: policies(e, parts, follow_up) for k, e in extractors.items()},
        }
        (settings.results_dir / name).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

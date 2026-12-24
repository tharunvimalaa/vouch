"""Does the certified threshold hold, what does it cost, and which score ranks best?

Fixed before any result: extractor full-0, alpha = 0.05, delta = 0.10. The first version also
fixed a logistic score and a zero-spare-error test sequence; both performed poorly (results kept
in risk_v1_preregistered.json) and were replaced using scripts/design_study.py, which never reads
the pool receipts used here.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from vouch.config import Settings
from vouch.data.io import load_processed
from vouch.evaluation import (
    aurc,
    confidence,
    extract_all,
    policy_row,
    predict_all,
    sums_agree,
    wrong_records,
)
from vouch.extraction import Extraction
from vouch.models.baselines import BoostedExtractor
from vouch.models.tagger import Extractor, TokenTagger
from vouch.models.train import pick_device
from vouch.risk.control import certify, evaluate, select_threshold
from vouch.risk.score import BoostedScore, FusionScore, StumpScore, cross_fitted_scores

ALPHAS = (0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20)
DELTA = 0.10
CALIB = 200
GROUPS = {
    "arithmetic": ("sum_check", "cash_check", "items_check"),
    "ocr": ("min_field_ocr_conf", "mean_ocr_conf"),
    "model": ("min_field_prob", "total_prob", "competing_total", "possible_missed_field"),
    "rules": ("rules_agree",),
    "structure": ("conflicting_values", "fields_found"),
}


def resplit(
    scores: np.ndarray,
    wrong: np.ndarray,
    reference: np.ndarray,
    reference_wrong: np.ndarray,
    repeats: int,
) -> list[dict[str, object]]:
    """Calibrate on 200 receipts, measure on the rest, many times."""
    rng = np.random.default_rng(7)
    orders = [rng.permutation(len(scores)) for _ in range(repeats)]
    rows: list[dict[str, object]] = []
    for alpha in ALPHAS:
        for rule in ("empirical", "add_one", "sequential", "certified"):
            coverage, over = [], 0
            errors = accepted = 0
            for order in orders:
                calib, held = order[:CALIB], order[CALIB:]
                if rule == "certified":
                    chosen = certify(
                        scores[calib], wrong[calib], reference, alpha, DELTA, reference_wrong
                    )
                else:
                    chosen = select_threshold(scores[calib], wrong[calib], alpha, DELTA, rule)  # type: ignore[arg-type]
                out = evaluate(scores[held], wrong[held], chosen.threshold)
                coverage.append(out.coverage)
                over += out.risk > alpha
                errors += out.errors
                accepted += out.accepted
            rows.append(
                {
                    "alpha": alpha,
                    "rule": rule,
                    "coverage": float(np.mean(coverage)),
                    "coverage_range": np.quantile(coverage, [0.05, 0.95]).tolist(),
                    # Zero-coverage splits have no risk, so pool counts instead of averaging.
                    "pooled_risk": errors / accepted if accepted else 0.0,
                    "splits_over_alpha": over / repeats,
                    "splits_accepting_nothing": float(np.mean(np.array(coverage) == 0)),
                }
            )
    return rows


def without(items: list[Extraction], group: tuple[str, ...]) -> list[Extraction]:
    """Hold a group of signals constant, which removes them from any score."""
    return [replace(e, signals={**e.signals, **dict.fromkeys(group, 0.0)}) for e in items]


def study(name: str, repeats: int) -> dict[str, object]:
    settings = Settings()
    docs, splits = load_processed(settings.data_dir)
    fit, pool = ([docs[i] for i in splits[k]] for k in ("score_fit", "pool"))
    extractor: Extractor
    if name == "boosted_trees":
        extractor = BoostedExtractor().fit([docs[i] for i in splits["fit"]])
    else:
        extractor = TokenTagger(settings.artifacts_dir / "runs" / name, device=pick_device())
    fit_items = extract_all(fit, predict_all(extractor, fit), "ocr")
    pool_items = extract_all(pool, predict_all(extractor, pool), "ocr")
    fit_wrong, wrong = wrong_records(fit, fit_items), wrong_records(pool, pool_items)

    plain = confidence(pool_items)
    fixed = [policy_row("post everything", np.ones(len(pool)), wrong, 0.0)]
    fixed += [policy_row(f"confidence > {t}", plain, wrong, t) for t in (0.90, 0.95, 0.99)]
    fixed.append(policy_row("arithmetic agrees", sums_agree(pool_items), wrong, 0.5))

    stumps = StumpScore().fit(fit_items, fit_wrong).score(pool_items)
    result: dict[str, object] = {
        "error_rate": float(wrong.mean()),
        "fixed_policies": fixed,
        "resplits": resplit(
            stumps, wrong, cross_fitted_scores(fit_items, fit_wrong), fit_wrong, repeats
        ),
    }
    if name == "boosted_trees":
        return result
    result["resplits_confidence"] = resplit(plain, wrong, confidence(fit_items), fit_wrong, repeats)

    scores = {
        "min_field_prob": plain,
        "logistic": FusionScore().fit(fit_items, fit_wrong).score(pool_items),
        "boosted": BoostedScore().fit(fit_items, fit_wrong).score(pool_items),
        "stumps": stumps,
    }
    for group_name, group in GROUPS.items():
        model = StumpScore().fit(without(fit_items, group), fit_wrong)
        scores[f"without_{group_name}"] = model.score(without(pool_items, group))
    samples = np.random.default_rng(0).integers(0, len(pool), (1000, len(pool)))
    result["bootstrap_aurc"] = {
        k: [aurc(s[i], wrong[i]) for i in samples] for k, s in scores.items()
    }
    result["aurc"] = {k: aurc(s, wrong) for k, s in scores.items()}
    if name == "full-0":
        ids = np.array([d.id for d in pool])
        np.savez(settings.results_dir / "pool_scores.npz", wrong=wrong, ids=ids, **scores)
    return result


def combine_ranking(results: list[dict[str, object]]) -> dict[str, object]:
    """Mean over seeds. The same receipts are resampled for every seed and score, so the
    differences are paired."""
    boot: dict[str, np.ndarray] = {
        k: np.mean([r["bootstrap_aurc"][k] for r in results], axis=0)  # type: ignore[index, attr-defined]
        for k in results[0]["bootstrap_aurc"]  # type: ignore[attr-defined]
    }
    out: dict[str, object] = {}
    for k, values in boot.items():
        out[k] = {
            "aurc": float(np.mean([r["aurc"][k] for r in results])),  # type: ignore[index]
            "ci": np.quantile(values, [0.025, 0.975]).tolist(),
            "minus_confidence_ci": np.quantile(
                values - boot["min_field_prob"], [0.025, 0.975]
            ).tolist(),
            "minus_stumps_ci": np.quantile(values - boot["stumps"], [0.025, 0.975]).tolist(),
        }
    for r in results:
        del r["bootstrap_aurc"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=300)
    args = parser.parse_args()
    report: dict[str, object] = {"delta": DELTA, "calib_docs": CALIB, "repeats": args.repeats}
    names = ["full-0", "full-1", "full-2", "boosted_trees"]
    with ProcessPoolExecutor(4) as pool:
        jobs = [pool.submit(study, name, args.repeats) for name in names]
        results = [job.result() for job in jobs]
    report["ranking"] = combine_ranking(results[:3])
    report.update({n.replace("full-", "seed_"): r for n, r in zip(names, results, strict=True)})
    (Settings().results_dir / "risk.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Sort the deployed model's mistakes on the pool by cause, and list the ones it would post."""

import json
from collections import Counter

import numpy as np

from vouch.config import POSTING_FIELDS, Settings
from vouch.data.io import load_processed
from vouch.data.records import magnitudes, posting_record, records_match
from vouch.evaluation import extract_all, predict_all, wrong_records
from vouch.models.tagger import TokenTagger
from vouch.risk.policy import Policy


def main() -> None:
    settings = Settings()
    docs, splits = load_processed(settings.data_dir)
    pool = [docs[i] for i in splits["pool"]]
    tagger = TokenTagger(settings.model_dir, backend=settings.backend)
    policy = Policy.load(settings.model_dir / "policy.json")
    items = extract_all(
        pool, predict_all(tagger, pool, cache=settings.model_dir / "pool_predictions.npz"), "ocr"
    )
    wrong = wrong_records(pool, items)
    posted = (
        policy.score_model.score(items)
        >= policy.certificate(settings.alpha, settings.delta).threshold
    )

    causes: Counter[str] = Counter()
    fields: Counter[str] = Counter()
    slipped = []
    for doc, item, bad, auto in zip(pool, items, wrong, posted, strict=True):
        if not bad:
            continue
        # If perfect labels on the OCR words still give a wrong record, OCR lost the value.
        readable = records_match(doc.record, posting_record(doc.ocr_words))
        cause = "model" if readable else "ocr"
        causes[cause] += 1
        differing = {}
        for name in POSTING_FIELDS:
            gold, found = magnitudes(doc.record[name]), magnitudes(item.record[name])
            if gold != found:
                kind = "missed" if not found else "invented" if not gold else "wrong value"
                fields[f"{name}: {kind}"] += 1
                differing[name] = {"gold": gold, "found": found}
        if auto:
            checks = {k: item.signals[k] for k in ("sum_check", "cash_check", "items_check")}
            slipped.append({"id": doc.id, "cause": cause, "fields": differing, "checks": checks})
    report = {
        "documents": len(pool),
        "wrong": int(wrong.sum()),
        "posted": int(np.sum(posted)),
        "wrong_and_posted": slipped,
        "by_cause": causes,
        "by_field": dict(fields.most_common()),
    }
    print(json.dumps(report, indent=1))
    (settings.results_dir / "errors.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

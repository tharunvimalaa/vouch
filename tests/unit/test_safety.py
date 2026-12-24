"""When must a receipt NOT be posted? These are the rules that protect the ledger."""

from pathlib import Path

import numpy as np
import pytest

from vouch.config import POSTING_FIELDS, Settings
from vouch.extraction import SIGNALS, Extraction
from vouch.monitoring.drift import STATISTICS, DriftMonitor
from vouch.risk.policy import Policy
from vouch.risk.score import StumpScore
from vouch.serving.pipeline import Pipeline
from vouch.serving.store import Store


def _pipeline(folder: Path, alpha: float = 0.05) -> Pipeline:
    rng = np.random.default_rng(0)
    scores = np.linspace(0, 1, 300)
    reference = {k: rng.normal(0.9, 0.02, 300).tolist() for k in STATISTICS}
    pipeline = Pipeline.__new__(Pipeline)  # skip loading OCR and the model
    pipeline.settings = Settings(alpha=alpha)
    pipeline.store = Store(folder)
    pipeline.policy = Policy(
        StumpScore(), scores, scores < 0.3, scores, scores < 0.3, reference, 0.4
    )
    pipeline.monitor = DriftMonitor(reference, window=50, alarm_level=0.4)
    return pipeline


def _item(total: float | None = 100.0) -> Extraction:
    record: dict[str, list[float]] = {f: [] for f in POSTING_FIELDS}
    if total is not None:
        record["total.total_price"] = [total]
    return Extraction(record, [], dict.fromkeys(SIGNALS, 0.0))


def _reasons(pipeline: Pipeline, score: float, item: Extraction | None = None) -> list[str]:
    return pipeline._review_reasons(item or _item(), score, pipeline.certificate())


def _fill(pipeline: Pipeline, centre: float) -> None:
    rng = np.random.default_rng(1)
    for i in range(50):
        value = {k: float(rng.normal(centre, 0.02)) for k in STATISTICS}
        pipeline.store.add(f"{i:032x}", "r", "posted", {"score": 0.9}, value)


def test_only_scores_above_the_threshold_are_posted(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)
    assert _reasons(pipeline, 0.9) == []
    assert _reasons(pipeline, 0.1) == ["Score is below the certified threshold."]


def test_missing_total_is_never_posted(tmp_path: Path) -> None:
    assert "No total" in _reasons(_pipeline(tmp_path), 1.0, _item(None))[0]


def test_nothing_is_posted_without_a_certificate(tmp_path: Path) -> None:
    assert "No threshold" in _reasons(_pipeline(tmp_path, alpha=0.001), 1.0)[0]


@pytest.mark.parametrize(("centre", "paused"), [(0.9, False), (0.7, True)])
def test_drift_pauses_posting(tmp_path: Path, centre: float, paused: bool) -> None:
    pipeline = _pipeline(tmp_path)
    _fill(pipeline, centre)
    assert bool(_reasons(pipeline, 0.99)) is paused


def test_policy_survives_a_save_and_load(tmp_path: Path) -> None:
    policy = _pipeline(tmp_path).policy
    policy.save(tmp_path / "policy.json")
    loaded = Policy.load(tmp_path / "policy.json")
    assert loaded.certificate(0.05, 0.1) == policy.certificate(0.05, 0.1)

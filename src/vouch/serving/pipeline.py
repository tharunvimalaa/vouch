"""Image in, decision out."""

import threading
import time
from typing import Any

from PIL import Image

from vouch.config import Settings
from vouch.extraction import Extraction, analyse
from vouch.models.tagger import TokenTagger
from vouch.monitoring.drift import STATISTICS, DriftMonitor, DriftReport
from vouch.ocr.engine import OcrEngine
from vouch.risk.control import Selection
from vouch.risk.policy import Policy, finite_or_none
from vouch.serving.store import Store


class Pipeline:
    def __init__(self, settings: Settings, store: Store) -> None:
        self.settings = settings
        self.store = store
        self.ocr = OcrEngine(threads=settings.ocr_threads)
        self.tagger = TokenTagger(settings.model_dir, backend=settings.backend)
        self.policy = Policy.load(settings.model_dir / "policy.json")
        self.monitor = DriftMonitor(
            self.policy.drift_reference, settings.drift_window, self.policy.drift_alarm_level
        )
        self._lock = threading.Lock()  # OCR sessions are not documented as thread-safe

    def certificate(self, alpha: float | None = None) -> Selection:
        return self.policy.certificate(alpha or self.settings.alpha, self.settings.delta)

    def drift(self) -> DriftReport:
        recent = self.store.recent_statistics(self.settings.drift_window)
        return self.monitor.check({k: recent.get(k, []) for k in STATISTICS})

    def process(self, image: Image.Image) -> tuple[str, dict[str, Any], dict[str, float]]:
        """Return (status, result, drift statistics)."""
        with self._lock:
            started = time.perf_counter()
            words = self.ocr.read(image)
            read = time.perf_counter()
            probs = self.tagger.predict(words, image.width, image.height)
            item = analyse(words, probs, image.width, image.height)
            done = time.perf_counter()
        score = float(self.policy.score_model.score([item])[0])
        certificate = self.certificate()
        reasons = self._review_reasons(item, score, certificate)
        result = {
            "width": image.width,
            "height": image.height,
            "score": score,
            "threshold": finite_or_none(certificate.threshold),
            "alpha": certificate.alpha,
            "reasons": reasons,
            "record": item.record,
            "fields": [vars(f) for f in item.fields],
            "signals": item.signals,
            "contributions": self.policy.score_model.contributions(item),
            "word_boxes": [w.box for w in words],
            "timing_ms": {"ocr": (read - started) * 1000, "extract": (done - read) * 1000},
        }
        statistics = {
            "mean_ocr_conf": item.signals["mean_ocr_conf"],
            "min_field_ocr_conf": item.signals["min_field_ocr_conf"],
            "score": score,
        }
        return ("review" if reasons else "posted"), result, statistics

    def _review_reasons(self, item: Extraction, score: float, certificate: Selection) -> list[str]:
        reasons = []
        if not item.postable:
            reasons.append("No total was found on the receipt.")
        elif finite_or_none(certificate.threshold) is None:
            reasons.append(f"No threshold can be certified at {certificate.alpha:.0%} risk.")
        elif score < certificate.threshold:
            reasons.append("Score is below the certified threshold.")
        if self.drift().alarm:
            reasons.append("Recent documents no longer look like the calibration set.")
        return reasons

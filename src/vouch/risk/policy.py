"""The deployable decision policy: score model, calibration evidence, drift reference."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vouch.risk.control import Selection, certify
from vouch.risk.score import StumpScore


@dataclass
class Policy:
    score_model: StumpScore
    calib_scores: np.ndarray
    calib_wrong: np.ndarray
    grid_reference: np.ndarray  # scores of non-calibration documents
    grid_reference_wrong: np.ndarray
    drift_reference: dict[str, list[float]]
    drift_alarm_level: float

    def certificate(self, alpha: float, delta: float) -> Selection:
        """Recomputed from stored calibration results, so any alpha can be asked for."""
        return certify(
            self.calib_scores,
            self.calib_wrong,
            self.grid_reference,
            alpha,
            delta,
            self.grid_reference_wrong,
        )

    def curve(self) -> list[dict[str, float]]:
        order = np.argsort(-self.calib_scores, kind="stable")
        errors = np.cumsum(self.calib_wrong[order])
        n = len(order)
        return [
            {
                "coverage": (i + 1) / n,
                "risk": float(errors[i] / (i + 1)),
                "threshold": float(self.calib_scores[order[i]]),
                "wrong": bool(self.calib_wrong[order[i]]),
            }
            for i in range(n)
        ]

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(
                {
                    "score_model": self.score_model.to_json(),
                    "calib_scores": self.calib_scores.tolist(),
                    "calib_wrong": self.calib_wrong.astype(bool).tolist(),
                    "grid_reference": self.grid_reference.tolist(),
                    "grid_reference_wrong": self.grid_reference_wrong.astype(bool).tolist(),
                    "drift_reference": self.drift_reference,
                    "drift_alarm_level": self.drift_alarm_level,
                }
            )
        )

    @classmethod
    def load(cls, path: Path) -> "Policy":
        data = json.loads(path.read_text())
        return cls(
            StumpScore.from_json(data["score_model"]),
            np.array(data["calib_scores"], float),
            np.array(data["calib_wrong"], bool),
            np.array(data["grid_reference"], float),
            np.array(data["grid_reference_wrong"], bool),
            data["drift_reference"],
            data["drift_alarm_level"],
        )


def finite_or_none(value: float) -> float | None:
    """JSON has no infinity; None means that nothing can be certified."""
    return value if math.isfinite(value) else None

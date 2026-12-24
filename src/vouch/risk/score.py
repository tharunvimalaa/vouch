"""Combine signals into one score: the estimated probability that a record is fully right."""

import math

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from vouch.extraction import SIGNALS, Extraction

# Probabilities near 0 or 1 carry their information in the tails.
_LOGIT_SIGNALS = {
    "min_field_prob",
    "total_prob",
    "competing_total",
    "possible_missed_field",
    "min_field_ocr_conf",
    "mean_ocr_conf",
}


def transform(name: str, value: float) -> float:
    if name in _LOGIT_SIGNALS:
        p = min(max(value, 1e-6), 1 - 1e-6)
        return math.log(p / (1 - p))
    return value


def matrix(items: list[Extraction], signals: tuple[str, ...] = SIGNALS) -> np.ndarray:
    return np.array([[transform(s, e.signals[s]) for s in signals] for e in items])


class FusionScore:
    """Logistic regression, so each signal's contribution can be shown exactly."""

    def __init__(self, signals: tuple[str, ...] = SIGNALS) -> None:
        self.signals = signals
        self.mean = np.zeros(len(signals))
        self.scale = np.ones(len(signals))
        self.weights = np.zeros(len(signals))
        self.intercept = 0.0

    def fit(self, items: list[Extraction], wrong: np.ndarray) -> "FusionScore":
        x = matrix(items, self.signals)
        self.mean, self.scale = x.mean(0), np.where(x.std(0) > 1e-9, x.std(0), 1.0)
        right = ~np.asarray(wrong, bool)
        if right.all() or not right.any():
            raise ValueError("score fitting needs both right and wrong documents")
        model = LogisticRegression(alpha=2.0, max_iter=5000).fit(
            (x - self.mean) / self.scale, right
        )
        self.weights, self.intercept = model.coef_[0], float(model.intercept_[0])
        return self

    def contributions(self, item: Extraction) -> dict[str, float]:
        x = (matrix([item], self.signals)[0] - self.mean) / self.scale
        return dict(zip(self.signals, (x * self.weights).tolist(), strict=True))

    def score(self, items: list[Extraction]) -> np.ndarray:
        """Records with no total score 0 so that they always go to review."""
        if not items:
            return np.zeros(0)
        z = (matrix(items, self.signals) - self.mean) / self.scale @ self.weights + self.intercept
        postable = np.array([e.postable for e in items])
        return np.asarray(np.where(postable, 1 / (1 + np.exp(-z)), 0.0))

    def to_json(self) -> dict[str, object]:
        return {
            "signals": list(self.signals),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "weights": self.weights.tolist(),
            "intercept": self.intercept,
        }

    @classmethod
    def from_json(cls, data: dict) -> "FusionScore":
        score = cls(tuple(data["signals"]))
        score.mean, score.scale = np.array(data["mean"]), np.array(data["scale"])
        score.weights, score.intercept = np.array(data["weights"]), float(data["intercept"])
        return score


class StumpScore:
    """Boosted depth-1 trees. Each tree reads one signal, so the model is a sum of per-signal
    step functions: contributions are exact, and it serialises to plain JSON."""

    def __init__(self) -> None:
        self.intercept = 0.0
        self.stumps: list[tuple[int, float, float, float]] = []  # signal, cut, below, above

    def fit(self, items: list[Extraction], wrong: np.ndarray) -> "StumpScore":
        right = ~np.asarray(wrong, bool)
        if right.all() or not right.any():
            raise ValueError("score fitting needs both right and wrong documents")
        model = GradientBoostingClassifier(
            max_depth=1, n_estimators=100, learning_rate=0.05, min_samples_leaf=5, random_state=0
        ).fit(matrix(items), right)
        self.intercept = float(np.log(right.mean() / (1 - right.mean())))
        self.stumps = []
        for (tree,) in model.estimators_:
            t = tree.tree_
            if t.node_count == 3:
                below, above = (
                    float(t.value[k, 0, 0]) * model.learning_rate
                    for k in (t.children_left[0], t.children_right[0])
                )
                self.stumps.append((int(t.feature[0]), float(t.threshold[0]), below, above))
        return self

    def _parts(self, items: list[Extraction]) -> np.ndarray:
        # Trees compare in float32; matching that keeps values on a cut on the right side.
        x = matrix(items).astype(np.float32)
        parts = np.zeros((len(items), len(SIGNALS)))
        for signal, cut, below, above in self.stumps:
            parts[:, signal] += np.where(x[:, signal] <= cut, below, above)
        return parts

    def contributions(self, item: Extraction) -> dict[str, float]:
        """Log-odds each signal adds to ``intercept``."""
        return dict(zip(SIGNALS, self._parts([item])[0].tolist(), strict=True))

    def score(self, items: list[Extraction]) -> np.ndarray:
        """Records with no total score 0 so that they always go to review."""
        if not items:
            return np.zeros(0)
        p = 1 / (1 + np.exp(-(self._parts(items).sum(1) + self.intercept)))
        return np.asarray(np.where([e.postable for e in items], p, 0.0))

    def to_json(self) -> dict[str, object]:
        return {"signals": list(SIGNALS), "intercept": self.intercept, "stumps": self.stumps}

    @classmethod
    def from_json(cls, data: dict) -> "StumpScore":
        if tuple(data["signals"]) != SIGNALS:
            raise ValueError("policy was fitted on different signals; run scripts/export.py")
        score = cls()
        score.intercept = float(data["intercept"])
        score.stumps = [(int(a), float(b), float(c), float(d)) for a, b, c, d in data["stumps"]]
        return score


def cross_fitted_scores(items: list[Extraction], wrong: np.ndarray, folds: int = 5) -> np.ndarray:
    """Scores for the fitting documents from models that did not see them.

    They place the threshold grid, so in-sample optimism would push it too high.
    """
    order = np.random.default_rng(0).permutation(len(items))
    out = np.zeros(len(items))
    for fold in np.array_split(order, folds):
        rest = np.setdiff1d(order, fold)
        model = StumpScore().fit([items[i] for i in rest], wrong[rest])
        out[fold] = model.score([items[i] for i in fold])
    return out


class BoostedScore:
    """Higher-capacity alternative, used only for comparison."""

    def fit(self, items: list[Extraction], wrong: np.ndarray) -> "BoostedScore":
        with threadpool_limits(1):  # threads cost far more than they save on 100 rows
            self.model = HistGradientBoostingClassifier(
                max_depth=2, max_iter=60, learning_rate=0.05, min_samples_leaf=10, random_state=0
            ).fit(matrix(items), ~np.asarray(wrong, bool))
        return self

    def score(self, items: list[Extraction]) -> np.ndarray:
        with threadpool_limits(1):
            p = self.model.predict_proba(matrix(items))[:, 1]
        return np.asarray(np.where([e.postable for e in items], p, 0.0))

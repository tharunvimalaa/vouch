"""Build the deployable model directory: weights, ONNX files and the calibrated policy.

The policy is calibrated with the backend that will serve it (VOUCH_BACKEND), because int8
rounding moves scores and a threshold set on one backend does not transfer to another.
"""

import argparse
import logging
import shutil

import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from vouch.config import Settings
from vouch.data.io import load_processed
from vouch.evaluation import extract_all, predict_all, wrong_records
from vouch.models.tagger import TokenTagger
from vouch.monitoring.drift import calibrate_alarm
from vouch.risk.policy import Policy
from vouch.risk.score import StumpScore, cross_fitted_scores


class Wrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, input_ids: torch.Tensor, bbox: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        out = self.model(input_ids=input_ids, bbox=bbox, attention_mask=attention_mask)
        return out.logits  # type: ignore[no-any-return]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="full-0")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    settings = Settings()
    target = settings.model_dir
    shutil.copytree(settings.artifacts_dir / "runs" / args.run, target, dirs_exist_ok=True)

    tagger = TokenTagger(target)
    ids = torch.ones(1, 16, dtype=torch.long)
    axes = {0: "batch", 1: "tokens"}
    torch.onnx.export(
        Wrapper(tagger.model),
        (ids, torch.zeros(1, 16, 4, dtype=torch.long), ids),
        str(target / "model.onnx"),
        input_names=["input_ids", "bbox", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={k: axes for k in ("input_ids", "bbox", "attention_mask", "logits")},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(target / "model.onnx", target / "model.int8.onnx", weight_type=QuantType.QInt8)

    docs, splits = load_processed(settings.data_dir)
    fit, pool = ([docs[i] for i in splits[k]] for k in ("score_fit", "pool"))
    served = TokenTagger(target, backend=settings.backend)
    fit_items = extract_all(fit, predict_all(served, fit), "ocr")
    cache = target / "pool_predictions.npz"  # reused by scripts/error_analysis.py
    cache.unlink(missing_ok=True)
    pool_items = extract_all(pool, predict_all(served, pool, cache=cache), "ocr")
    fit_wrong = wrong_records(fit, fit_items)
    score_model = StumpScore().fit(fit_items, fit_wrong)
    scores = score_model.score(pool_items)
    wrong = wrong_records(pool, pool_items)
    reference = {
        "mean_ocr_conf": [e.signals["mean_ocr_conf"] for e in pool_items],
        "min_field_ocr_conf": [e.signals["min_field_ocr_conf"] for e in pool_items],
        "score": scores.tolist(),
    }
    level = calibrate_alarm(
        {k: np.array(v) for k, v in reference.items()}, settings.drift_window, streams=1000
    )
    grid_reference = cross_fitted_scores(fit_items, fit_wrong)
    policy = Policy(score_model, scores, wrong, grid_reference, fit_wrong, reference, level)
    policy.save(target / "policy.json")
    logging.info("%s: %s", settings.backend, policy.certificate(settings.alpha, settings.delta))


if __name__ == "__main__":
    main()

"""LayoutLM token classifier: inference with either PyTorch or ONNX Runtime."""

import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from vouch.config import LABELS
from vouch.data.schema import Word
from vouch.models.encoding import collate, encode

BASE_MODEL = "microsoft/layoutlm-base-uncased"


class Extractor(Protocol):
    def predict(self, words: list[Word], width: int, height: int) -> np.ndarray:
        """Class probabilities, shape (len(words), len(LABELS))."""
        ...


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return shifted / shifted.sum(axis=-1, keepdims=True)


class TokenTagger:
    """Loads a directory written by ``vouch.models.train``."""

    def __init__(self, model_dir: Path, backend: str = "torch", device: str = "cpu") -> None:
        from transformers import AutoTokenizer

        meta = json.loads((model_dir / "vouch.json").read_text())
        if tuple(meta["labels"]) != LABELS:
            raise ValueError(f"{model_dir} was trained with a different label set")
        self.use_layout: bool = meta["use_layout"]
        self.tokenizer: Any = AutoTokenizer.from_pretrained(model_dir)
        self.backend = backend
        self.device = device
        if backend == "torch":
            from transformers import LayoutLMForTokenClassification

            self.model: Any = LayoutLMForTokenClassification.from_pretrained(model_dir)
            self.model.to(device).eval()
        else:
            import onnxruntime as ort

            name = "model.int8.onnx" if backend == "onnx-int8" else "model.onnx"
            self.session = ort.InferenceSession(
                str(model_dir / name), providers=["CPUExecutionProvider"]
            )

    def _logits(self, batch: dict[str, np.ndarray]) -> np.ndarray:
        inputs = {k: batch[k] for k in ("input_ids", "bbox", "attention_mask")}
        if self.backend != "torch":
            return np.asarray(self.session.run(["logits"], inputs)[0])
        import torch

        with torch.inference_mode():
            tensors = {k: torch.from_numpy(v).to(self.device) for k, v in inputs.items()}
            return np.asarray(self.model(**tensors).logits.float().cpu().numpy())

    def predict(self, words: list[Word], width: int, height: int) -> np.ndarray:
        probs = np.zeros((len(words), len(LABELS)))
        probs[:, 0] = 1.0
        if not words:
            return probs
        for feature in encode(self.tokenizer, words, width, height, self.use_layout):
            out = softmax(self._logits(collate([feature], self.tokenizer.pad_token_id)))[0]
            for position, index in enumerate(feature["word_index"]):
                if index >= 0:
                    probs[index] = out[position]
        return probs

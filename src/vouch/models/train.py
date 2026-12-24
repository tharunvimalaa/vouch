"""Fine-tune LayoutLM for receipt field tagging."""

import copy
import json
import logging
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vouch.config import LABEL_TO_ID, LABELS, POSTING_FIELDS
from vouch.data.schema import Document, Word
from vouch.models.encoding import collate, encode
from vouch.models.tagger import BASE_MODEL

log = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    name: str = "full"
    seed: int = 0
    epochs: int = 12
    batch_size: int = 8
    lr: float = 5e-5
    weight_decay: float = 0.01
    use_layout: bool = True
    use_ocr_words: bool = True  # also train on real OCR output, not only clean annotations
    augment: bool = True
    base_model: str = BASE_MODEL


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def augment(words: list[Word], rng: random.Random) -> list[Word]:
    """Random digits (so amounts are not memorised) and random shift and scale of the page."""
    scale = rng.uniform(0.9, 1.1)
    dx, dy = rng.uniform(-20, 20), rng.uniform(-20, 20)
    out = []
    for word in words:
        x0, y0, x1, y1 = word.box
        text = word.text
        if rng.random() < 0.5:
            text = re.sub(r"[1-9]", lambda _: str(rng.randint(1, 9)), text)
        box = (x0 * scale + dx, y0 * scale + dy, x1 * scale + dx, y1 * scale + dy)
        out.append(Word(text, box, word.conf, word.label, word.line))
    return out


def build_features(
    docs: list[Document], tokenizer: Any, config: TrainConfig, rng: random.Random | None
) -> list[dict[str, Any]]:
    features = []
    for doc in docs:
        sources = [doc.words]
        if config.use_ocr_words and doc.ocr_words:
            sources.append(doc.ocr_words)
        for words in sources:
            if rng is not None:
                words = augment(words, rng)
            features += encode(
                tokenizer, words, doc.width, doc.height, config.use_layout, with_labels=True
            )
    return features


def length_batches(
    features: list[dict[str, Any]], size: int, rng: random.Random
) -> list[list[dict[str, Any]]]:
    """Random batches of similar length: shuffle, sort inside large chunks, shuffle batches."""
    shuffled = rng.sample(features, len(features))
    batches = []
    for start in range(0, len(shuffled), size * 16):
        chunk = sorted(shuffled[start : start + size * 16], key=lambda f: len(f["input_ids"]))
        batches += [chunk[i : i + size] for i in range(0, len(chunk), size)]
    rng.shuffle(batches)
    return batches


def field_f1(model: Any, features: list[dict[str, Any]], pad_id: int, device: str) -> float:
    """Micro F1 over words labelled with a posting field."""
    posting = {LABEL_TO_ID[f] for f in POSTING_FIELDS}
    tp = fp = fn = 0
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(features), 16):
            batch = collate(features[start : start + 16], pad_id, multiple=32)
            labels = batch.pop("labels")
            logits = model(**{k: torch.from_numpy(v).to(device) for k, v in batch.items()}).logits
            predictions = logits.argmax(-1).cpu().numpy()
            for predicted, gold in zip(predictions[labels >= 0], labels[labels >= 0], strict=True):
                if predicted in posting:
                    tp += int(predicted == gold)
                    fp += int(predicted != gold)
                if gold in posting:
                    fn += int(predicted != gold)
    return 2 * tp / max(2 * tp + fp + fn, 1)


def train(
    config: TrainConfig, fit_docs: list[Document], dev_docs: list[Document], out_dir: Path
) -> dict[str, float]:
    from transformers import AutoTokenizer, LayoutLMForTokenClassification

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    rng = random.Random(config.seed)
    device = pick_device()

    tokenizer = AutoTokenizer.from_pretrained(config.base_model)
    model = LayoutLMForTokenClassification.from_pretrained(
        config.base_model, num_labels=len(LABELS)
    ).to(device)
    dev_features = build_features(dev_docs, tokenizer, config, None)
    dev_features.sort(key=lambda f: len(f["input_ids"]))
    steps_per_epoch = -(
        -len(build_features(fit_docs, tokenizer, config, None)) // config.batch_size
    )
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    total_steps = steps_per_epoch * config.epochs
    warmup = max(total_steps // 10, 1)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser,
        lambda s: min((s + 1) / warmup, max(0.0, (total_steps - s) / max(total_steps - warmup, 1))),
    )

    best_f1, best_state, history = -1.0, None, []
    started = time.time()
    for epoch in range(config.epochs):
        features = build_features(fit_docs, tokenizer, config, rng if config.augment else None)
        model.train()
        losses = []
        for items in length_batches(features, config.batch_size, rng):
            batch = collate(items, tokenizer.pad_token_id, multiple=32)
            out = model(**{k: torch.from_numpy(v).to(device) for k, v in batch.items()})
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            optimiser.zero_grad(set_to_none=True)
            losses.append(float(out.loss.detach()))
        f1 = field_f1(model, dev_features, tokenizer.pad_token_id, device)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "dev_f1": f1})
        log.info(
            "%s seed %d epoch %d loss %.4f dev_f1 %.4f",
            config.name,
            config.seed,
            epoch,
            history[-1]["loss"],
            f1,
        )
        if f1 > best_f1:
            best_f1 = f1
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})

    assert best_state is not None
    model.load_state_dict(best_state)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.cpu().save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    (out_dir / "vouch.json").write_text(
        json.dumps(
            {"labels": list(LABELS), "use_layout": config.use_layout, "config": asdict(config)},
            indent=2,
        )
    )
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    return {
        "best_dev_f1": best_f1,
        "train_seconds": time.time() - started,
        "final_loss": history[-1]["loss"],
    }

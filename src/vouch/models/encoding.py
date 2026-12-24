"""Turn words and pixel boxes into LayoutLM inputs, splitting long documents into windows."""

from typing import Any

import numpy as np

from vouch.config import LABEL_TO_ID
from vouch.data.records import group_rows
from vouch.data.schema import Word

MAX_LENGTH = 512
IGNORE = -100


def reading_order(words: list[Word]) -> list[int]:
    """Indices of ``words`` sorted top-to-bottom, left-to-right."""
    position = {id(w): i for i, w in enumerate(words)}
    return [position[id(w)] for row in group_rows(words) for w in row]


def normalise_box(box: tuple[float, ...], width: int, height: int) -> list[int]:
    x0, y0, x1, y1 = box
    scaled = [x0 / width, y0 / height, x1 / width, y1 / height]
    out = [int(min(max(v, 0.0), 1.0) * 1000) for v in scaled]
    return [out[0], out[1], max(out[0], out[2]), max(out[1], out[3])]


def encode(
    tokenizer: Any,
    words: list[Word],
    width: int,
    height: int,
    use_layout: bool = True,
    with_labels: bool = False,
) -> list[dict[str, Any]]:
    """One feature dict per window. ``word_index`` maps first sub-tokens back to ``words``."""
    order = reading_order(words)
    pieces = []
    for i in order:
        ids = tokenizer.encode(words[i].text, add_special_tokens=False)[:16]
        if ids:
            pieces.append((i, ids))

    windows: list[list[tuple[int, list[int]]]] = [[]]
    length = 0
    for piece in pieces:
        if length + len(piece[1]) > MAX_LENGTH - 2:
            windows.append([])
            length = 0
        windows[-1].append(piece)
        length += len(piece[1])

    features = []
    for window in windows:
        input_ids = [tokenizer.cls_token_id]
        bbox = [[0, 0, 0, 0]]
        labels = [IGNORE]
        word_index = [-1]
        for i, ids in window:
            box = normalise_box(words[i].box, width, height) if use_layout else [0, 0, 0, 0]
            for j, token in enumerate(ids):
                input_ids.append(token)
                bbox.append(box)
                word_index.append(i if j == 0 else -1)
                labels.append(LABEL_TO_ID[words[i].label] if with_labels and j == 0 else IGNORE)
        input_ids.append(tokenizer.sep_token_id)
        bbox.append([1000, 1000, 1000, 1000] if use_layout else [0, 0, 0, 0])
        labels.append(IGNORE)
        word_index.append(-1)
        features.append(
            {"input_ids": input_ids, "bbox": bbox, "labels": labels, "word_index": word_index}
        )
    return features


def collate(
    features: list[dict[str, Any]], pad_id: int, multiple: int = 1
) -> dict[str, np.ndarray]:
    """Pad to the longest item, rounded up to ``multiple`` to limit distinct tensor shapes."""
    longest = max(len(f["input_ids"]) for f in features)
    length = min(-(-longest // multiple) * multiple, MAX_LENGTH)

    def pad(key: str, value: Any) -> np.ndarray:
        return np.array(
            [f[key] + [value] * (length - len(f[key])) for f in features], dtype=np.int64
        )

    return {
        "input_ids": pad("input_ids", pad_id),
        "bbox": pad("bbox", [0, 0, 0, 0]),
        "attention_mask": np.array(
            [[1] * len(f["input_ids"]) + [0] * (length - len(f["input_ids"])) for f in features],
            dtype=np.int64,
        ),
        "labels": pad("labels", IGNORE),
    }

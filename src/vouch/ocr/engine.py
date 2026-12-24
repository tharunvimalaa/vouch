"""RapidOCR wrapper that returns whole words."""

import logging
from typing import Any

import numpy as np
from PIL import Image

from vouch.data.schema import Word

log = logging.getLogger(__name__)
_MERGE_GAP = 0.25  # fragments closer than this fraction of text height are one word


def merge_fragments(fragments: list[Word]) -> list[Word]:
    """RapidOCR sometimes splits a word into letters; rejoin touching pieces of one line."""
    merged: list[Word] = []
    for word in sorted(fragments, key=lambda w: (w.line, w.box[0])):
        previous = merged[-1] if merged else None
        height = word.box[3] - word.box[1]
        if (
            previous
            and previous.line == word.line
            and word.box[0] - previous.box[2] < _MERGE_GAP * height
        ):
            a, b = previous.box, word.box
            merged[-1] = Word(
                previous.text + word.text,
                (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])),
                min(previous.conf, word.conf),
                line=word.line,
            )
            continue
        merged.append(word)
    return merged


class OcrEngine:
    def __init__(self, threads: int = -1, max_side: int = 960) -> None:
        """``threads`` caps ONNX Runtime threads; set it when several engines share a machine."""
        from rapidocr import RapidOCR

        self.max_side = max_side  # 0 keeps the original size; see scripts/ocr_resolution.py
        self._engine: Any = RapidOCR(
            params={
                "Global.log_level": "error",
                # The line-angle classifier turns upright amounts upside down
                # ("2909" is read as "6062"). Photos are already upright via EXIF.
                "Global.use_cls": False,
                "EngineConfig.onnxruntime.intra_op_num_threads": threads,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1 if threads > 0 else -1,
            }
        )

    def read(self, image: Image.Image) -> list[Word]:
        """Read a reduced copy; if that finds nothing (faint print), read the original."""
        if self.max_side and max(image.size) > self.max_side:
            words = self._read_at(image, self.max_side / max(image.size))
            if words:
                return words
        return self._read_at(image, 1.0)

    def _read_at(self, image: Image.Image, scale: float) -> list[Word]:
        if scale != 1.0:
            image = image.resize((round(image.width * scale), round(image.height * scale)))
        bgr = np.asarray(image.convert("RGB"))[:, :, ::-1]
        output = self._engine(bgr, return_word_box=True)
        if not output.txts:  # word_results holds a placeholder when no text is found
            return []
        fragments = []
        for line, group in enumerate(output.word_results or ()):
            for text, conf, quad in group:
                if not text.strip() or quad is None:
                    continue
                points = np.asarray(quad, dtype=float) / scale
                x0, y0 = points.min(axis=0)
                x1, y1 = points.max(axis=0)
                fragments.append(
                    Word(
                        text.strip(),
                        (float(x0), float(y0), float(x1), float(y1)),
                        float(conf),
                        line=line,
                    )
                )
        return merge_fragments(fragments)

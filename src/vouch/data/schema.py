"""Core record types."""

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Word:
    text: str
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels
    conf: float = 1.0
    label: str = "O"
    line: int = -1  # annotation line id (gold) or OCR line index


@dataclass
class Document:
    id: str
    split: str
    width: int
    height: int
    words: list[Word]  # gold annotation words
    record: dict[str, list[float]] = field(default_factory=dict)  # posting field -> amounts
    ocr_words: list[Word] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Document":
        for key in ("words", "ocr_words"):
            data[key] = [Word(**{**w, "box": tuple(w["box"])}) for w in data[key]]
        return cls(**data)

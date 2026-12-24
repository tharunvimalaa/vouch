from types import SimpleNamespace

from PIL import Image

from vouch.ocr.engine import OcrEngine


class FakeOcr:
    """Finds text only when the image is at least ``needs`` pixels tall."""

    def __init__(self, needs: int) -> None:
        self.needs = needs
        self.calls: list[int] = []

    def __call__(self, pixels, return_word_box):  # type: ignore[no-untyped-def]
        self.calls.append(pixels.shape[0])
        if pixels.shape[0] < self.needs:
            return SimpleNamespace(txts=None, word_results=((),))
        quad = [[10, 10], [50, 10], [50, 30], [10, 30]]
        return SimpleNamespace(txts=("5.000",), word_results=((("5.000", 0.9, quad),),))


def _engine(needs: int) -> OcrEngine:
    engine = OcrEngine.__new__(OcrEngine)
    engine.max_side = 500
    engine._engine = FakeOcr(needs)
    return engine


def test_boxes_are_mapped_back_to_the_original_size() -> None:
    word = _engine(0).read(Image.new("RGB", (400, 1000)))[0]
    assert word.box == (20, 20, 100, 60)


def test_faint_receipts_are_retried_at_full_size() -> None:
    engine = _engine(800)
    word = engine.read(Image.new("RGB", (400, 1000)))[0]
    assert engine._engine.calls == [500, 1000]
    assert word.box == (10, 10, 50, 30)


def test_blank_image_gives_no_words() -> None:
    assert _engine(9999).read(Image.new("RGB", (400, 1000))) == []

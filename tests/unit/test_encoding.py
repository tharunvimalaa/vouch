import random

from vouch.data.schema import Word
from vouch.models.encoding import IGNORE, MAX_LENGTH, encode, normalise_box
from vouch.models.train import augment, length_batches


class CharTokenizer:
    cls_token_id, sep_token_id, pad_token_id = 1, 2, 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) for c in text]


def _words(n: int) -> list[Word]:
    return [Word("abcd", (0, 20.0 * i, 40, 20.0 * i + 10), label="menu.nm") for i in range(n)]


def test_long_documents_are_windowed_without_losing_words() -> None:
    features = encode(CharTokenizer(), _words(400), 100, 9000, with_labels=True)
    assert len(features) > 1
    assert all(len(f["input_ids"]) <= MAX_LENGTH for f in features)
    seen = [i for f in features for i in f["word_index"] if i >= 0]
    assert sorted(seen) == list(range(400))


def test_only_first_subtoken_is_labelled() -> None:
    feature = encode(CharTokenizer(), _words(1), 100, 100, with_labels=True)[0]
    assert [label != IGNORE for label in feature["labels"]] == [False, True] + [False] * 4


def test_boxes_are_clipped_to_the_model_range() -> None:
    assert normalise_box((-5, 0, 300, 50), 200, 100) == [0, 0, 1000, 500]


def test_augmentation_keeps_labels_and_number_format() -> None:
    words = [Word("60.000", (0, 0, 10, 10), label="total.total_price")]
    for seed in range(20):
        out = augment(words, random.Random(seed))[0]
        assert out.label == "total.total_price"
        assert len(out.text) == 6 and out.text[2:] == ".000"


def test_length_batches_keep_every_feature_once() -> None:
    features = [{"input_ids": [0] * n, "n": n} for n in range(1, 300)]
    batches = length_batches(features, 8, random.Random(0))
    assert sorted(f["n"] for b in batches for f in b) == list(range(1, 300))

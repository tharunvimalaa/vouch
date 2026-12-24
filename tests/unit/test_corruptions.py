import numpy as np
import pytest
from PIL import Image

from vouch.data.corruptions import CORRUPTIONS


@pytest.mark.parametrize("name", CORRUPTIONS)
def test_faults_change_the_image_repeatably_and_leave_the_input_alone(name: str) -> None:
    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 255, (300, 200, 3), dtype=np.uint8))
    before = np.asarray(image).copy()
    first, second = CORRUPTIONS[name](image), CORRUPTIONS[name](image)
    assert first.mode == "RGB" and first.width >= 200 and first.height >= 300
    assert np.array_equal(np.asarray(first), np.asarray(second))
    assert np.array_equal(np.asarray(image), before)
    assert first.size != image.size or not np.array_equal(np.asarray(first), before)

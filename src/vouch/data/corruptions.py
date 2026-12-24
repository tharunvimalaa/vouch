"""Capture faults a phone camera or scanner produces, applied before OCR."""

import io
from collections.abc import Callable

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def _scale(image: Image.Image) -> float:
    """Severity is relative to page size, so small and large photos degrade alike."""
    return max(image.size) / 1000


def blur(image: Image.Image) -> Image.Image:
    return image.filter(ImageFilter.GaussianBlur(2.2 * _scale(image)))


def rotate(image: Image.Image) -> Image.Image:
    return image.rotate(
        6, expand=True, fillcolor=(128, 128, 128), resample=Image.Resampling.BICUBIC
    )


def low_resolution(image: Image.Image) -> Image.Image:
    factor = 420 / max(image.size)
    small = image.resize((max(1, int(image.width * factor)), max(1, int(image.height * factor))))
    return small.resize(image.size, Image.Resampling.BILINEAR)


def jpeg(image: Image.Image) -> Image.Image:
    small = image.copy()
    small.thumbnail((900, 900))
    buffer = io.BytesIO()
    small.save(buffer, "JPEG", quality=8)
    return Image.open(buffer).convert("RGB").resize(image.size)


def noise(image: Image.Image) -> Image.Image:
    rng = np.random.default_rng(image.width * 100_003 + image.height)
    pixels = np.asarray(image, dtype=np.float32)
    noisy = np.clip(pixels + rng.normal(0, 45, pixels.shape), 0, 255)
    return Image.fromarray(noisy.astype(np.uint8))


def faded(image: Image.Image) -> Image.Image:
    return ImageEnhance.Brightness(ImageEnhance.Contrast(image).enhance(0.25)).enhance(0.7)


def mild_blur(image: Image.Image) -> Image.Image:
    return image.filter(ImageFilter.GaussianBlur(1.1 * _scale(image)))


def mild_rotate(image: Image.Image) -> Image.Image:
    return image.rotate(
        2, expand=True, fillcolor=(128, 128, 128), resample=Image.Resampling.BICUBIC
    )


def mild_jpeg(image: Image.Image) -> Image.Image:
    buffer = io.BytesIO()
    small = image.copy()
    small.thumbnail((1200, 1200))
    small.save(buffer, "JPEG", quality=25)
    return Image.open(buffer).convert("RGB").resize(image.size)


def motion_blur(image: Image.Image) -> Image.Image:
    """Hand shake: average copies shifted along a diagonal."""
    length = max(3, round(9 * _scale(image)))
    pixels = np.asarray(image, dtype=np.float32)
    total = np.zeros_like(pixels)
    for step in range(length):
        total += np.roll(pixels, (step // 2, step), axis=(0, 1))
    return Image.fromarray((total / length).astype(np.uint8))


def low_light(image: Image.Image) -> Image.Image:
    """Underexposed photo: dark, with the sensor noise that comes with it."""
    rng = np.random.default_rng(image.width * 100_003 + image.height)
    dark = 255 * (np.asarray(image, dtype=np.float32) / 255) ** 1.6 * 0.35
    return Image.fromarray(np.clip(dark + rng.normal(0, 8, dark.shape), 0, 255).astype(np.uint8))


def shadow(image: Image.Image) -> Image.Image:
    """A soft-edged shadow over the lower right, as from a hand or phone."""
    x = np.linspace(0, 1, image.width)[None, :]
    y = np.linspace(0, 1, image.height)[:, None]
    shade = 1 - 0.7 / (1 + np.exp(-(x + y - 1.0) * 25))
    pixels = np.asarray(image, dtype=np.float32) * shade[..., None]
    return Image.fromarray(pixels.astype(np.uint8))


def perspective(image: Image.Image) -> Image.Image:
    """Photo taken at an angle: the top edge is 24% narrower than the bottom."""
    w, h = image.size
    inset = 0.12 * w
    # Output corner -> input corner, solved for PIL's eight projective coefficients.
    source = [(0, 0), (w, 0), (w, h), (0, h)]
    target = [(inset, 0), (w - inset, 0), (w, h), (0, h)]
    rows, values = [], []
    for (x, y), (u, v) in zip(target, source, strict=True):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        values += [u, v]
    coefficients = np.linalg.solve(np.array(rows, float), np.array(values, float))
    return image.transform(
        image.size,
        Image.Transform.PERSPECTIVE,
        coefficients.tolist(),
        Image.Resampling.BICUBIC,
        fillcolor=(128, 128, 128),
    )


CORRUPTIONS: dict[str, Callable[[Image.Image], Image.Image]] = {
    "blur": blur,
    "rotate": rotate,
    "low_resolution": low_resolution,
    "jpeg": jpeg,
    "noise": noise,
    "faded": faded,
    "mild_blur": mild_blur,
    "mild_rotate": mild_rotate,
    "mild_jpeg": mild_jpeg,
    "motion_blur": motion_blur,
    "low_light": low_light,
    "shadow": shadow,
    "perspective": perspective,
}

"""Paths, label set and settings shared by training, evaluation and serving."""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

# Header amounts that make up the posting record. A document is wrong if any differs.
POSTING_FIELDS = (
    "total.total_price",
    "sub_total.subtotal_price",
    "sub_total.tax_price",
    "sub_total.service_price",
    "sub_total.discount_price",
)

# Token classes. Rare CORD categories fall into "O".
LABELS = (
    "O",
    *POSTING_FIELDS,
    "total.cashprice",
    "total.changeprice",
    "total.creditcardprice",
    "total.emoneyprice",
    "total.menuqty_cnt",
    "total.menutype_cnt",
    "sub_total.etc",
    "menu.nm",
    "menu.cnt",
    "menu.unitprice",
    "menu.price",
    "menu.discountprice",
    "menu.sub.nm",
    "menu.sub.price",
)
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}


class Settings(BaseSettings):
    """Runtime settings, overridable with VOUCH_* environment variables."""

    model_config = SettingsConfigDict(env_prefix="VOUCH_", protected_namespaces=())

    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    results_dir: Path = Path("experiments/results")
    model_dir: Path = Path("artifacts/model")
    store_dir: Path = Path("artifacts/store")  # uploaded images and the SQLite file
    samples_dir: Path = Path("samples")
    web_dir: Path = Path("web/dist")
    max_upload_bytes: int = 10 * 1024 * 1024
    max_image_pixels: int = 25_000_000
    backend: Literal["torch", "onnx", "onnx-int8"] = "onnx"
    ocr_threads: int = -1  # -1 uses every core; lower it to run several workers
    # 5% is experimental: it was unreliable with this many calibration receipts (docs/REPORT.md).
    alpha: float = 0.10
    delta: float = 0.10
    drift_window: int = 50
    seed: int = 13

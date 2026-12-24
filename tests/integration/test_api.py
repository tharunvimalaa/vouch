"""API behaviour with a stub in place of OCR and the model."""

import io
import struct
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from vouch.config import Settings
from vouch.monitoring.drift import DriftReport
from vouch.risk.policy import Policy
from vouch.risk.score import StumpScore
from vouch.serving.api import create_app


class StubPipeline:
    def __init__(self) -> None:
        self.status = "review"
        scores = np.linspace(0, 1, 300)
        self.policy = Policy(StumpScore(), scores, scores < 0.3, scores, scores < 0.3, {}, 0.4)

    def certificate(self, alpha: float | None = None) -> Any:
        return self.policy.certificate(alpha or 0.05, 0.1)

    def drift(self) -> DriftReport:
        return DriftReport(False, False, 0, {}, 0.4)

    def process(self, image: Image.Image) -> tuple[str, dict[str, Any], dict[str, float]]:
        return self.status, {"score": 0.5, "width": image.width, "record": {}}, {"score": 0.5}


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    settings = Settings(
        store_dir=tmp_path / "store",
        samples_dir=tmp_path / "none",
        web_dir=tmp_path / "none",
        max_upload_bytes=200_000,
    )
    with TestClient(create_app(settings, StubPipeline())) as test_client:
        yield test_client


def _png(size: tuple[int, int] = (40, 60)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, "PNG")
    return buffer.getvalue()


def _upload(client: TestClient, data: bytes, name: str = "r.png") -> Any:
    return client.post("/api/documents", files={"file": (name, data, "image/png")})


def test_upload_is_stored_and_listed(client: TestClient) -> None:
    created = _upload(client, _png())
    assert created.status_code == 201
    doc_id = created.json()["id"]
    assert [d["id"] for d in client.get("/api/documents").json()] == [doc_id]
    assert client.get(f"/api/documents/{doc_id}/image").headers["content-type"] == "image/jpeg"


def test_non_image_is_rejected(client: TestClient) -> None:
    assert _upload(client, b"%PDF-1.4 not an image").status_code == 415


def test_truncated_image_is_rejected(client: TestClient) -> None:
    assert _upload(client, _png((300, 300))[:-30]).status_code == 415


def test_large_file_is_rejected(client: TestClient) -> None:
    assert _upload(client, b"0" * 300_000).status_code == 413


def test_pixel_bomb_is_rejected_before_decoding(client: TestClient) -> None:
    def chunk(kind: bytes, body: bytes) -> bytes:
        return (
            struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
        )

    header = struct.pack(">IIBBBBB", 50_000, 50_000, 8, 2, 0, 0, 0)
    bomb = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", b"") + chunk(b"IEND", b"")
    assert _upload(client, bomb).status_code == 413


def test_path_in_filename_is_stripped(client: TestClient) -> None:
    assert _upload(client, _png(), "../../etc/passwd.png").json()["name"] == "passwd.png"


@pytest.mark.parametrize("doc_id", ["nope", "0" * 32, "..%2F..%2Fetc"])
def test_unknown_documents_are_404(client: TestClient, doc_id: str) -> None:
    assert client.get(f"/api/documents/{doc_id}").status_code == 404


def test_review_happens_once(client: TestClient) -> None:
    doc_id = _upload(client, _png()).json()["id"]
    body = {"record": {"total.total_price": [60000]}}
    first = client.post(f"/api/documents/{doc_id}/review", json=body)
    assert first.json()["status"] == "reviewed"
    assert first.json()["corrected"] == body["record"]
    assert client.post(f"/api/documents/{doc_id}/review", json=body).status_code == 409


def test_unknown_field_in_review_is_rejected(client: TestClient) -> None:
    doc_id = _upload(client, _png()).json()["id"]
    answer = client.post(f"/api/documents/{doc_id}/review", json={"record": {"evil": [1]}})
    assert answer.status_code == 422


def test_policy_reports_when_nothing_can_be_certified(client: TestClient) -> None:
    assert client.get("/api/policy?alpha=0.05").json()["threshold"] is not None
    strict = client.get("/api/policy?alpha=0.001").json()
    assert strict["threshold"] is None and strict["coverage"] == 0
    assert client.get("/api/policy?alpha=2").status_code == 422


def test_non_finite_amounts_are_rejected(client: TestClient) -> None:
    doc_id = _upload(client, _png()).json()["id"]
    body = '{"record": {"total.total_price": [NaN]}}'
    headers = {"content-type": "application/json"}
    answer = client.post(f"/api/documents/{doc_id}/review", content=body, headers=headers)
    assert 400 <= answer.status_code < 500
    assert client.get(f"/api/documents/{doc_id}").json()["status"] == "review"

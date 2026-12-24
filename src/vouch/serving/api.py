"""HTTP API. Single process, no authentication: bind it to localhost or put a proxy in front."""

import io
import json
import logging
import re
import uuid
import warnings
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Query, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field, FiniteFloat, field_validator

from vouch.config import POSTING_FIELDS, Settings
from vouch.risk.policy import finite_or_none
from vouch.serving.pipeline import Pipeline
from vouch.serving.store import Store

log = logging.getLogger("vouch.api")
_ID = re.compile(r"^[0-9a-f]{32}$")
_FORMATS = ("JPEG", "PNG", "WEBP")


class Correction(BaseModel):
    record: dict[str, Annotated[list[FiniteFloat], Field(max_length=20)]]

    @field_validator("record")
    @classmethod
    def known_fields(cls, value: dict[str, list[float]]) -> dict[str, list[float]]:
        if unknown := set(value) - set(POSTING_FIELDS):
            raise ValueError(f"unknown fields: {sorted(unknown)}")
        return value


def decode_image(data: bytes, max_pixels: int) -> Image.Image:
    """Decode an untrusted upload, checking dimensions before pixels are read."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(data), formats=_FORMATS)
        if image.width * image.height > max_pixels:
            raise HTTPException(413, "The image has too many pixels.")
        return ImageOps.exif_transpose(image).convert("RGB")
    except Image.DecompressionBombError as error:
        raise HTTPException(413, "The image has too many pixels.") from error
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
        raise HTTPException(415, "Upload a JPEG, PNG or WebP image.") from error


def create_app(settings: Settings | None = None, pipeline: Any = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.store = Store(settings.store_dir)
        app.state.pipeline = pipeline or Pipeline(settings, app.state.store)
        yield

    app = FastAPI(title="Vouch", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, error: RequestValidationError) -> JSONResponse:
        """Report the problem without echoing input, which may be NaN and not valid JSON."""
        detail = [{"loc": e["loc"], "msg": e["msg"]} for e in error.errors()]
        return JSONResponse({"detail": detail}, status_code=422)

    @app.middleware("http")
    async def guard(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        length = request.headers.get("content-length", "0")
        # A little headroom for the multipart envelope around the file.
        if not length.isdigit() or int(length) > settings.max_upload_bytes + 10_000:
            return Response("Upload is too large.", status_code=413)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'"
            if not request.url.path.startswith(("/docs", "/openapi"))
            else "frame-ancestors 'none'"
        )
        return response

    async def handle(
        data: bytes, name: str, annotated: dict[str, list[float]] | None = None
    ) -> dict[str, Any]:
        image = await run_in_threadpool(decode_image, data, settings.max_image_pixels)
        status, result, statistics = await run_in_threadpool(app.state.pipeline.process, image)
        result["annotated"] = annotated  # known answer, for sample receipts only
        doc_id = uuid.uuid4().hex
        image.save(app.state.store.images / f"{doc_id}.jpg", quality=90)
        app.state.store.add(doc_id, name, status, result, statistics)
        log.info("document %s: %s score=%.3f", doc_id, status, result["score"])
        return fetch(doc_id)

    def fetch(doc_id: str) -> dict[str, Any]:
        found = app.state.store.get(doc_id) if _ID.match(doc_id) else None
        if found is None:
            raise HTTPException(404, "No such document.")
        return dict(found)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/documents", status_code=201)
    async def upload(file: UploadFile) -> dict[str, Any]:
        data = await file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(413, "The file is too large.")
        return await handle(data, Path(file.filename or "upload").name[:120])

    @app.get("/api/documents")
    def documents(limit: Annotated[int, Query(ge=1, le=500)] = 100) -> list[dict[str, Any]]:
        return list(app.state.store.latest(limit))

    @app.get("/api/documents/{doc_id}")
    def document(doc_id: str) -> dict[str, Any]:
        return fetch(doc_id)

    @app.get("/api/documents/{doc_id}/image")
    def image(doc_id: str) -> FileResponse:
        fetch(doc_id)
        return FileResponse(app.state.store.images / f"{doc_id}.jpg", media_type="image/jpeg")

    @app.post("/api/documents/{doc_id}/review")
    def review(doc_id: str, correction: Correction) -> dict[str, Any]:
        fetch(doc_id)
        if not app.state.store.correct(doc_id, correction.record):
            raise HTTPException(409, "This document is not waiting for review.")
        return fetch(doc_id)

    def sample_paths() -> dict[str, Path]:
        return {p.stem: p for p in sorted(settings.samples_dir.glob("*.jpg"))}

    @app.get("/api/samples")
    def samples() -> list[str]:
        return list(sample_paths())

    @app.get("/api/samples/{name}/image")
    def sample_image(name: str) -> FileResponse:
        if name not in (paths := sample_paths()):
            raise HTTPException(404, "No such sample.")
        return FileResponse(paths[name], media_type="image/jpeg")

    @app.post("/api/samples/{name}", status_code=201)
    async def run_sample(name: str) -> dict[str, Any]:
        if name not in (paths := sample_paths()):
            raise HTTPException(404, "No such sample.")
        answers = settings.samples_dir / "answers.json"
        known = json.loads(answers.read_text()) if answers.exists() else {}
        return await handle(paths[name].read_bytes(), name, known.get(name))

    @app.get("/api/policy")
    def policy(alpha: Annotated[float | None, Query(gt=0, lt=0.5)] = None) -> dict[str, Any]:
        certificate = app.state.pipeline.certificate(alpha)
        return {
            "alpha": certificate.alpha,
            "delta": certificate.delta,
            "threshold": finite_or_none(certificate.threshold),
            "coverage": certificate.coverage,
            "calibration_risk": certificate.calib_risk,
            "calibration_documents": certificate.n_calib,
            "deployed_alpha": settings.alpha,
            "curve": app.state.pipeline.policy.curve(),
        }

    @app.get("/api/drift")
    def drift() -> dict[str, Any]:
        return {**vars(app.state.pipeline.drift()), "needed": settings.drift_window}

    if settings.web_dir.exists():
        app.mount("/", StaticFiles(directory=settings.web_dir, html=True), name="web")
    return app

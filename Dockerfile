FROM node:24-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-default-groups --no-install-project
COPY src ./src
RUN uv sync --frozen --no-default-groups
COPY samples ./samples
COPY --from=web /web/dist ./web/dist
RUN useradd --create-home app && mkdir -p artifacts/store artifacts/model && chown -R app artifacts
# RapidOCR fetches its weights on first use; do it now so the container starts offline.
RUN .venv/bin/python -c "from vouch.ocr.engine import OcrEngine; OcrEngine()" && chown -R app .venv/lib/python3.12/site-packages/rapidocr
USER app
EXPOSE 8000
# The first start downloads the model, unless one is mounted.
HEALTHCHECK --start-period=600s CMD [".venv/bin/python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/health')"]
CMD ["sh", "-c", ".venv/bin/vouch download && exec .venv/bin/vouch serve --host 0.0.0.0"]

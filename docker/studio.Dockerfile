# syntax=docker/dockerfile:1
# Production image: the built web app and the read-only API. No PyTorch, simulator or weights.
FROM node:24.20.0-bookworm-slim AS web
ARG GS_BASE_PATH=/guardianswarm
ENV GS_BASE_PATH=${GS_BASE_PATH}
WORKDIR /build
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM python:3.12.16-slim-bookworm AS deps
COPY requirements-server.lock.txt /tmp/
RUN python -m venv --without-pip /venv \
 && pip --disable-pip-version-check --python /venv/bin/python install --no-cache-dir --require-hashes -r /tmp/requirements-server.lock.txt

FROM python:3.12.16-slim-bookworm
ARG GS_BASE_PATH=/guardianswarm
ARG GS_REVISION=unknown
LABEL org.opencontainers.image.title="guardianswarm" \
      org.opencontainers.image.revision="${GS_REVISION}" \
      org.opencontainers.image.base-path="${GS_BASE_PATH}"
ENV PATH=/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    GS_BASE_PATH=${GS_BASE_PATH} GS_REVISION=${GS_REVISION} GS_DATA_DIR=/app/data/studio GS_WEB_DIR=/app/web
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin studio
WORKDIR /app
COPY --from=deps /venv /venv
COPY server/ ./server/
COPY data/studio/ ./data/studio/
COPY --from=web /build/dist/ ./web/
USER studio
EXPOSE 8600
HEALTHCHECK --interval=15s --timeout=4s --start-period=15s --retries=3 \
  CMD ["python", "-c", "import os,urllib.request as u; u.urlopen('http://127.0.0.1:8600'+os.environ['GS_BASE_PATH'].rstrip('/')+'/api/ready', timeout=3)"]
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8600", "--workers", "1", \
     "--limit-concurrency", "64", "--timeout-keep-alive", "10", "--timeout-graceful-shutdown", "10", "--no-server-header"]

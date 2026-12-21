# syntax=docker/dockerfile:1

# ---- 1. build the React app ------------------------------------------------
FROM node:22-alpine AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---- 2. API + built UI in one small runtime image --------------------------
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ANONYMIZED_TELEMETRY=False \
    MODEL_CACHE_DIR=/opt/models \
    DATA_DIR=/app/data \
    STATIC_DIR=/app/static
WORKDIR /app

COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/app ./app
COPY backend/scripts ./scripts
COPY backend/sample_docs ./sample_docs

# Bake models and the sample-document index into the image so a cold start on a
# sleeping free host is seconds, not minutes.
RUN mkdir -p /opt/models /app/data \
 && python -m scripts.download_models \
 && python -m scripts.prebuild_index

COPY --from=web /web/dist ./static

RUN useradd --create-home --uid 1000 appuser && chown -R appuser /app /opt/models
USER appuser

EXPOSE 8000
# Hosts such as Render inject $PORT; locally it defaults to 8000.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

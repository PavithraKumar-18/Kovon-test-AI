# syntax=docker/dockerfile:1
FROM python:3.11-slim AS base

# libgl1 / libglib2.0-0 : required by opencv-python-headless (pulled in by paddleocr)
# curl                  : used by the container HEALTHCHECK below
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        libglib2.0-0 \
        libgl1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PaddleOCR/PaddleX cache models under $HOME/.paddlex. Pin HOME to /app now so
# the pre-download step below and the container at runtime both resolve the
# model cache to the same place. Container runs as root throughout, per
# SageMaker's hosting contract (see note near CMD below).
ENV HOME=/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# --- Pre-download PaddleOCR models into the image ---
# Without this, the first request after a cold start has to download ~150MB
# of models from the internet before it can serve anything. On SageMaker
# Serverless -- which scales to zero and cold-starts per idle cycle -- that
# cost gets paid over and over, and outright fails if the endpoint's network
# config has no internet egress. Baking the models in means every cold start
# only pays for process startup, not a network download.
RUN python -c "from paddleocr import PaddleOCR; PaddleOCR(use_textline_orientation=True, lang='en')"

COPY app.py .
COPY serve /usr/local/bin/serve
RUN chmod +x /usr/local/bin/serve

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8080/ping || exit 1

# SageMaker starts inference containers by running `docker run <image> serve`,
# which REPLACES whatever CMD is set here -- CMD is only used for local/manual
# runs. SageMaker also expects the container to run as root; do not add a
# non-root USER, it can cause silent permission failures before the app logs
# anything.
CMD ["serve"]

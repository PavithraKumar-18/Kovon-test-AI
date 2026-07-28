# syntax=docker/dockerfile:1
FROM python:3.11-slim AS base

# tesseract-ocr : the actual OCR engine binary pytesseract wraps
# curl          : used by the container HEALTHCHECK below
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY serve /usr/local/bin/serve
RUN chmod +x /usr/local/bin/serve

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8080/ping || exit 1

# SageMaker starts inference containers by running `docker run <image> serve`,
# which REPLACES whatever CMD is set here. SageMaker also expects the
# container to run as root -- no non-root USER.
CMD ["serve"]

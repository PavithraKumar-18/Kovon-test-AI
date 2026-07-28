"""
Standalone Tesseract endpoint for SageMaker.

Exposes:
  GET  /health       -> plain liveness check
  GET  /ping         -> SageMaker's health check contract (200 only once the
                         tesseract binary has been verified callable)
  POST /invocations  -> SageMaker's inference contract: raw image bytes as
                         the body, file type given by the Content-Type header

Scope: OCR only, images only (no PDF rendering) -- same contract shape as
the PaddleOCR endpoint, so callers can treat the two consistently. There is
no model to load here (Tesseract has no learned weights), so "readiness"
just means the binary is present and callable.
"""

import io
import logging
import threading

import pypdfium2 as pdfium
import pytesseract
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from PIL import Image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("tesseract-endpoint")

app = FastAPI(title="Tesseract Endpoint", version="1.0.0")

CONTENT_TYPE_TO_PIL_OK = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/tiff",
    "image/bmp",
    "image/webp",
}
PDF_CONTENT_TYPE = "application/pdf"
ACCEPTED_CONTENT_TYPES = CONTENT_TYPE_TO_PIL_OK | {PDF_CONTENT_TYPE}

_lock = threading.Lock()
_ready = False


@app.on_event("startup")
def verify_tesseract_on_startup():
    global _ready
    logger.info("Verifying tesseract binary is callable...")
    try:
        version = pytesseract.get_tesseract_version()
        logger.info(f"Tesseract {version} ready.")
        _ready = True
    except Exception as e:
        logger.error(f"Tesseract binary not usable: {e}")
        _ready = False


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ping")
def ping():
    if not _ready:
        return JSONResponse(content={"status": "not_ready"}, status_code=503)
    return JSONResponse(content={}, status_code=200)


def render_pdf_pages_to_images(pdf_bytes: bytes, dpi: int = 200):
    """Render every page of a PDF to a PIL image using pypdfium2 (pure CPU,
    no system poppler dependency needed -- keeps the image light)."""
    scale = dpi / 72  # pdfium's native unit is 72 dpi
    pdf = pdfium.PdfDocument(pdf_bytes)
    images = []
    try:
        for page in pdf:
            bitmap = page.render(scale=scale)
            images.append(bitmap.to_pil())
    finally:
        pdf.close()
    return images


@app.post("/invocations")
async def invocations(request: Request):
    content_type = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    if content_type not in ACCEPTED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported or missing Content-Type '{content_type}'. "
                f"Expected one of: {sorted(ACCEPTED_CONTENT_TYPES)}"
            ),
        )

    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="Empty request body.")

    try:
        if content_type == PDF_CONTENT_TYPE:
            images = render_pdf_pages_to_images(body)
        else:
            img = Image.open(io.BytesIO(body))
            img.load()
            images = [img]
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not decode input: {e}")

    try:
        with _lock:
            page_texts = [pytesseract.image_to_string(img).strip() for img in images]
        return {
            "text": "\n".join(page_texts).strip(),
            "engine": "tesseract",
        }
    except Exception as e:
        logger.exception("Tesseract inference failed")
        raise HTTPException(status_code=500, detail=f"Tesseract inference failed: {e}")

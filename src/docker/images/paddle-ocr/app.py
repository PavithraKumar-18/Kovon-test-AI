"""
Standalone PaddleOCR endpoint for SageMaker.

Exposes:
  GET  /health       -> plain liveness check
  GET  /ping         -> SageMaker's health check contract (200 only once the
                         model has finished loading)
  POST /invocations  -> SageMaker's inference contract: raw image bytes as
                         the body, file type given by the Content-Type header

Scope: this container does OCR only. It does not render PDFs to images --
callers (Resume, Passport) are expected to send image bytes, the same way
Passport's existing pipeline already renders PDF pages to JPEGs before
running OCR on them. Keeping PDF rendering out of this endpoint keeps it a
single-purpose OCR service and avoids duplicating that logic here.

Config decision (flagged for follow-up): this uses PaddleOCR's plain default
config (use_textline_orientation=True, lang="en"), matching what Passport
already used. Resume's original in-process config used
text_detection_model_name="PP-OCRv6_small_det" /
text_recognition_model_name="PP-OCRv6_small_rec" with engine="transformers",
which pulls in torch on top of paddlepaddle -- a much heavier image and
slower cold start, which matters a lot on SageMaker Serverless. If a
side-by-side accuracy check on real resumes shows the plain config is worse
for Resume specifically, swap the PaddleOCR(...) call below and re-bake.
"""

import os
import json
import logging
import tempfile
import threading

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from paddleocr import PaddleOCR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("paddleocr-endpoint")

app = FastAPI(title="PaddleOCR Endpoint", version="1.0.0")

CONTENT_TYPE_TO_EXT = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/tiff": ".tiff",
    "image/bmp": ".bmp",
    "image/webp": ".webp",
    "application/pdf": ".pdf",
}

_ocr_lock = threading.Lock()
_ocr_engine = None


def build_ocr_engine() -> PaddleOCR:
    return PaddleOCR(use_textline_orientation=True, lang="en")


@app.on_event("startup")
def load_engine_on_startup():
    global _ocr_engine
    logger.info("Loading PaddleOCR engine at startup...")
    _ocr_engine = build_ocr_engine()
    logger.info("PaddleOCR engine ready.")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ping")
def ping():
    if _ocr_engine is None:
        return JSONResponse(content={"status": "loading"}, status_code=503)
    return JSONResponse(content={}, status_code=200)


def _extract_text_and_confidence(result):
    """Handle the various shapes PaddleOCR's predict() has returned across
    versions -- same defensive pattern the original Resume/Passport code
    used, centralized here so callers get one clean contract back."""
    text_lines = []
    confidences = []

    if result is None:
        return "", 0.0

    for res in result:
        if hasattr(res, "rec_texts") and res.rec_texts:
            text_lines.extend(res.rec_texts)
            if getattr(res, "rec_scores", None):
                confidences.extend(res.rec_scores)
        elif isinstance(res, dict) and "rec_texts" in res and res["rec_texts"]:
            text_lines.extend(res["rec_texts"])
            if res.get("rec_scores"):
                confidences.extend(res["rec_scores"])
        else:
            # Fallback: dump to JSON and pull the fields out, matching the
            # original in-process pipelines' fallback behavior.
            try:
                with tempfile.TemporaryDirectory() as tmpdir:
                    res.save_to_json(tmpdir)
                    for filename in os.listdir(tmpdir):
                        if filename.endswith(".json"):
                            with open(os.path.join(tmpdir, filename), "r", encoding="utf-8") as f:
                                data = json.load(f)
                                if "rec_texts" in data:
                                    text_lines.extend(data["rec_texts"])
                                if "rec_scores" in data:
                                    confidences.extend(data["rec_scores"])
            except Exception:
                logger.warning("Could not parse a PaddleOCR result item; skipping it.")

    extracted_text = " ".join(text_lines).strip()
    avg_confidence = round(sum(confidences) / len(confidences) * 100, 2) if confidences else 0.0
    return extracted_text, avg_confidence


@app.post("/invocations")
async def invocations(request: Request):
    content_type = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    ext = CONTENT_TYPE_TO_EXT.get(content_type)
    if ext is None:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported or missing Content-Type '{content_type}'. "
                f"Expected one of: {sorted(CONTENT_TYPE_TO_EXT)}"
            ),
        )

    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="Empty request body.")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(body)
            tmp_path = tmp.name

        with _ocr_lock:
            result = _ocr_engine.predict(tmp_path)

        text, avg_confidence = _extract_text_and_confidence(result)

        return {
            "text": text,
            "avg_confidence": avg_confidence,
            "engine": "paddleocr",
        }
    except Exception as e:
        logger.exception("PaddleOCR inference failed")
        raise HTTPException(status_code=500, detail=f"PaddleOCR inference failed: {e}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

"""
Resume text extraction: PyMuPDF fast path for digital PDFs, OCR SageMaker
endpoint fallback otherwise. Same logic as the original Resume_Lambda
project, minus the lambda_handler wrapper -- this is now called directly
by src/functions/documentRouter.py in-process, not invoked as its own
Lambda.

ASSUMPTION carried over unchanged: OCR_ENDPOINT_NAME defaults to
tesseract-endpoint per the 2026-07-20 decision to standardize on Tesseract
-- still UNTESTED against real resumes as of that change. Validate before
trusting in production.
"""

import json
import os
import tempfile

import fitz  # PyMuPDF

from src.utils.yukti.shared import config
from src.utils.yukti.shared.clients import get_sagemaker_runtime_client
from src.utils.http_utils import get_logger
# from src.utils.yukti.document_parsing.llm.openrouter_client import call_llm
from src.utils.yukti.llm.openrouter_client import call_llm

logger = get_logger("resume-extraction")
sagemaker_runtime = get_sagemaker_runtime_client()


def extract_text_via_pymupdf(file_path: str):
    try:
        doc = fitz.open(file_path)
        fast_text = ""
        for page in doc:
            fast_text += page.get_text("text") + "\n"
        doc.close()

        if len(fast_text.strip()) > 50:
            return {
                "text": fast_text.strip(),
                "ocr_accuracy": 100.0,
                "extraction_method": "PyMuPDF",
            }
    except Exception as e:
        logger.info(f"Fast PDF extraction failed: {e}. Falling back to OCR endpoint...")
    return None


def extract_text_via_ocr_endpoint(file_bytes: bytes, content_type: str):
    try:
        response = sagemaker_runtime.invoke_endpoint(
            EndpointName=config.RESUME_OCR_ENDPOINT_NAME,
            ContentType=content_type,
            Body=file_bytes,
        )
        payload = json.loads(response["Body"].read())
        return {
            "text": payload.get("text", ""),
            "ocr_accuracy": payload.get("avg_confidence", 0.0),
            "extraction_method": payload.get("engine", config.RESUME_OCR_ENDPOINT_NAME),
        }
    except Exception:
        logger.exception("OCR endpoint call failed")
        return {"text": "", "ocr_accuracy": 0.0, "extraction_method": "failed"}


def extract_text_from_file(file_path: str, file_bytes: bytes, content_type: str):
    if file_path.lower().endswith(".pdf"):
        fast_result = extract_text_via_pymupdf(file_path)
        if fast_result is not None:
            return fast_result
    return extract_text_via_ocr_endpoint(file_bytes, content_type)


def parse_resume(file_bytes: bytes, content_type: str) -> dict:
    """Entry point documentRouter.py calls directly. Handles its own temp
    file lifecycle so callers just pass bytes in and get a result dict."""
    ext = config.CONTENT_TYPE_TO_EXT_RESUME.get((content_type or "").lower())
    if ext is None:
        return {
            "error": f"Unsupported Content-Type '{content_type}'. "
                     f"Expected one of: {sorted(config.CONTENT_TYPE_TO_EXT_RESUME)}"
        }

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        extraction = extract_text_from_file(tmp_path, file_bytes, content_type)
        extracted_text = extraction["text"]

        if not extracted_text:
            return {
                "error": "Failed to extract text from the provided file.",
                "ocr_accuracy": extraction["ocr_accuracy"],
                "extraction_method": extraction["extraction_method"],
            }

        logger.info(f"Text extracted ({extraction['extraction_method']}, OCR accuracy: {extraction['ocr_accuracy']}%)")

        llm_result = call_llm(extracted_text)

        return {
            "extracted_fields": llm_result,
            "metadata": {
                "ocr_accuracy": extraction["ocr_accuracy"],
                "extraction_method": extraction["extraction_method"],
                "llm_model": config.OPENROUTER_MODEL,
            },
            "extracted_text": extracted_text,
        }
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

"""
documentRouter -- single Lambda entrypoint for the document-classification
pipeline.

ARCHITECTURE (stated explicitly since it's the one big assumption this file
rests on): passport and resume parsing run IN-PROCESS in this same Lambda,
as direct Python function calls into src/utils/yukti/document_parsing/ --
not as separate deployed Lambdas invoked over the network. That's inferred
from there being no passportParser.py/resumeParser.py under src/functions/;
if that's wrong and those should be separate Lambdas after all, the fix is
swapping the two direct calls below for lambda_client.invoke() calls (that
version was already built previously and is a straightforward revert).

PRACTICAL CONSEQUENCE OF THIS ARCHITECTURE, worth deciding on deliberately:
this Lambda's deployment package now needs PyMuPDF (fitz), requests, and
boto3 all bundled together -- not the near-empty boto3-only package
passport-parser had on its own. That's a heavier, more coupled deployment
than three independently-scaled Lambdas would be. Container image (like
resume's own Dockerfile) is probably the right deploy shape here rather
than a zip, given fitz's size -- confirm before wiring into serverless.yml.
"""

import base64
import json
import re

from src.utils.http_utils import get_logger, get_response, parse_upload_event
from src.utils.image_utils import resize_image_if_needed as _resize_image_if_needed
from src.utils.yukti.shared import config
from src.utils.yukti.shared.clients import get_sagemaker_runtime_client
from src.utils.yukti.document_parsing.passport.passport_logic import process_image as parse_passport
from src.utils.yukti.document_parsing.resume.resume_extraction import parse_resume

logger = get_logger("document-router")
sagemaker_runtime = get_sagemaker_runtime_client()

# --- Classification signals (unchanged from the original classifier) -------

MRZ_PATTERN = re.compile(
    r"[A-Z0-9<]{8,10}(?:IND|1ND|1N0|IN0|IAD|1AD)[A-Z0-9<%\*\/]{15,}"
)
PASSPORT_LABEL_PATTERN = re.compile(r"passport\s*(no|number)[:\s]*[a-z]\d{6,8}", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9.-]+")
PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+?\d{1,3}[-.\s]?)?\d{10}(?!\d)")
RESUME_KEYWORD_PATTERN = re.compile(
    r"\b(RESUME|CAREER OBJECTIVE|WORK EXPERIENCE|EDUCATION QUALIFICATION|"
    r"PROFESSIONAL SUMMARY|TECHNICAL SKILLS|PERSONAL DETAILS|DECLARATION)\b",
    re.IGNORECASE,
)


def classify_document(text: str):
    signals = {
        "mrz_match": bool(MRZ_PATTERN.search(text)),
        "passport_label_match": bool(PASSPORT_LABEL_PATTERN.search(text)),
        "email_match": bool(EMAIL_PATTERN.search(text)),
        "phone_match": bool(PHONE_PATTERN.search(text)),
        "resume_keyword_count": len(RESUME_KEYWORD_PATTERN.findall(text)),
    }

    if signals["mrz_match"]:
        return "passport", 0.95, signals

    resume_score = (
        int(signals["email_match"])
        + int(signals["phone_match"])
        + (1 if signals["resume_keyword_count"] >= 2 else 0)
    )
    if resume_score >= 2:
        confidence = 0.7 + 0.1 * min(resume_score, 3)
        return "resume", round(confidence, 2), signals

    if signals["passport_label_match"]:
        return "passport", 0.6, signals

    return "undetermined", 0.0, signals


def resize_image_if_needed(file_bytes: bytes, content_type: str):
    """Thin wrapper: supplies document-parsing's own thresholds to the
    generic resize helper, so call sites below don't need to know about
    config.RESIZABLE_CONTENT_TYPES / config.CLASSIFICATION_MAX_DIMENSION."""
    return _resize_image_if_needed(
        file_bytes,
        content_type,
        resizable_content_types=config.RESIZABLE_CONTENT_TYPES,
        max_dimension=config.CLASSIFICATION_MAX_DIMENSION,
    )


def get_classification_text(file_bytes: bytes, content_type: str) -> str:
    endpoint_name = (
        config.PDF_CLASSIFICATION_OCR_ENDPOINT_NAME
        if content_type == "application/pdf"
        else config.CLASSIFICATION_OCR_ENDPOINT_NAME
    )
    response = sagemaker_runtime.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType=content_type,
        Body=file_bytes,
    )
    payload = json.loads(response["Body"].read())
    return payload.get("text", "") or ""


def lambda_handler(event, context):
    try:
        try:
            file_bytes, content_type = parse_upload_event(event)
        except ValueError as e:
            return get_response(400, {"error": str(e)})

        classification_bytes, classification_content_type = resize_image_if_needed(file_bytes, content_type)
        classification_text = get_classification_text(classification_bytes, classification_content_type)
        logger.info(
            f"Classification OCR text length={len(classification_text)} "
            f"preview={classification_text[:200]!r}"
        )

        doc_type, confidence, signals = classify_document(classification_text)
        logger.info(f"Classified as '{doc_type}' (confidence={confidence}) signals={signals}")

        if doc_type == "resume":
            result = parse_resume(file_bytes, content_type)
            return get_response(200, {"document_type": doc_type, "confidence": confidence, "result": result})

        elif doc_type == "passport":
            result = parse_passport(file_bytes, content_type)
            return get_response(200, {"document_type": doc_type, "confidence": confidence, "result": result})

        else:
            return get_response(422, {
                "document_type": "undetermined",
                "signals": signals,
                "message": (
                    "Could not confidently classify this document as a resume "
                    "or passport. No business logic was run."
                ),
            })

    except Exception as e:
        logger.exception("Unhandled error in documentRouter Lambda")
        return get_response(500, {"error": str(e)})
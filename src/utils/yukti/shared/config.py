"""
Config for the document-parsing feature (src/utils/yukti/document_parsing).

Scoped under utils/yukti/ deliberately, not the top-level src/utils/ where
db.py lives -- db.py is shared across the whole app (including the
unrelated call-transcription functions); this config is specific to the
document-router/passport/resume pipeline and shouldn't be mixed with that.
"""

import os

AWS_REGION = os.environ.get("AWS_REGION", "ap-south-1")

SAGEMAKER_READ_TIMEOUT_SECONDS = int(os.environ.get("SAGEMAKER_READ_TIMEOUT_SECONDS", "280"))
SAGEMAKER_CONNECT_TIMEOUT_SECONDS = int(os.environ.get("SAGEMAKER_CONNECT_TIMEOUT_SECONDS", "10"))

CONTENT_TYPE_TO_EXT = {
    "application/pdf": ".pdf",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/tiff": ".tiff",
    "image/bmp": ".bmp",
    "image/webp": ".webp",
}

CONTENT_TYPE_TO_EXT_RESUME = {
    ct: ext for ct, ext in CONTENT_TYPE_TO_EXT.items()
    if ct in ("application/pdf", "image/png", "image/jpeg", "image/jpg")
}

RESIZABLE_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/tiff", "image/bmp", "image/webp"}
CLASSIFICATION_MAX_DIMENSION = int(os.environ.get("CLASSIFICATION_MAX_DIMENSION", "1600"))

def _endpoint_name_from_env(var_name: str, default: str) -> str:
    """boto3's invoke_endpoint() wants a plain endpoint NAME, but the yaml
    sets PADDLEOCR_ENDPOINT to a full ARN
    (arn:aws:sagemaker:...:endpoint/paddleocr-endpoint). This accepts
    either -- an ARN gets the last path segment stripped off, a plain
    name passes through unchanged."""
    value = os.environ.get(var_name, default)
    if value.startswith("arn:"):
        return value.rsplit("/", 1)[-1]
    return value


CLASSIFICATION_OCR_ENDPOINT_NAME = _endpoint_name_from_env("PADDLEOCR_ENDPOINT", "paddleocr-endpoint")
PDF_CLASSIFICATION_OCR_ENDPOINT_NAME = _endpoint_name_from_env("TESSERACT_ENDPOINT", "tesseract-endpoint")
RESUME_OCR_ENDPOINT_NAME = _endpoint_name_from_env("TESSERACT_ENDPOINT", "tesseract-endpoint")

OPENROUTER_SECRET_NAME = os.environ.get("OPENROUTER_SECRET_NAME", "openrouter-api-key")
OPENROUTER_MODEL = "meta-llama/llama-3.1-8b-instruct"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
"""
Generic API-Gateway event parsing and response shaping.

Moved here from utils/yukti/shared/http.py -- none of this is specific to
document-parsing. chat.py, transcript_analysis.py, or any other function
under src/functions/ can import these directly.
"""

import base64
import json
import logging


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(level=logging.INFO)
    return logging.getLogger(name)


def get_response(status_code: int, body: dict) -> dict:
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body, ensure_ascii=False),
    }


def parse_upload_event(event: dict):
    """Returns (file_bytes, content_type). Raises ValueError on missing
    content-type or empty body -- ASSUMES API Gateway HTTP API (payload
    format 2.0) with the file as a base64-encoded body."""
    content_type = (
        event.get("headers", {}).get("content-type")
        or event.get("headers", {}).get("Content-Type")
    )
    if not content_type:
        raise ValueError("Missing Content-Type header.")

    body = event.get("body", "")
    if event.get("isBase64Encoded"):
        file_bytes = base64.b64decode(body)
    else:
        file_bytes = body.encode("utf-8") if isinstance(body, str) else body

    if not file_bytes:
        raise ValueError("Empty request body.")

    return file_bytes, content_type

"""
Generic API-Gateway event parsing and response shaping.

Moved here from utils/yukti/shared/http.py -- none of this is specific to
document-parsing. chat.py, transcript_analysis.py, or any other function
under src/functions/ can import these directly.
"""

import base64
import json
import logging
import mimetypes
import re

import boto3

_s3_client = None


def _get_s3_client():
    global _s3_client
    if _s3_client is None:
        _s3_client = boto3.client("s3")
    return _s3_client


_S3_URI_PATTERN = re.compile(r"^s3://(?P<bucket>[^/]+)/(?P<key>.+)$")


def _fetch_from_s3(s3_uri: str):
    match = _S3_URI_PATTERN.match(s3_uri.strip())
    if not match:
        raise ValueError(f"Invalid s3_uri: {s3_uri!r}. Expected format s3://bucket/key")

    bucket, key = match.group("bucket"), match.group("key")
    try:
        obj = _get_s3_client().get_object(Bucket=bucket, Key=key)
    except Exception as e:
        raise ValueError(f"Could not fetch {s3_uri} from S3: {e}")

    file_bytes = obj["Body"].read()
    # Prefer guessing from the key's extension -- S3's stored ContentType is
    # only as reliable as whatever the uploader set, and is often a generic
    # binary/octet-stream. Fall back to it only if the extension is unknown.
    content_type, _ = mimetypes.guess_type(key)
    if not content_type:
        content_type = obj.get("ContentType") or "application/octet-stream"

    return file_bytes, content_type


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
    content-type, empty body, or an S3 fetch failure.

    Supports two input modes, chosen by Content-Type:
    1. Raw binary upload -- Content-Type is the file's own MIME type
       (application/pdf, image/jpeg, etc.); body is the file bytes.
    2. S3 reference -- Content-Type: application/json; body is
       {"s3_uri": "s3://bucket/key"}. The file itself never travels
       through the request payload -- the Lambda fetches it directly.
    """
    content_type = (
        event.get("headers", {}).get("content-type")
        or event.get("headers", {}).get("Content-Type")
    )
    if not content_type:
        raise ValueError("Missing Content-Type header.")

    body = event.get("body", "")

    if content_type.split(";")[0].strip().lower() == "application/json":
        if event.get("isBase64Encoded"):
            body = base64.b64decode(body).decode("utf-8")
        try:
            payload = json.loads(body)
        except (TypeError, json.JSONDecodeError):
            raise ValueError("Invalid JSON body.")

        s3_uri = payload.get("s3_uri")
        if not s3_uri:
            raise ValueError("JSON body must include 's3_uri', e.g. 's3://bucket/key'.")
        return _fetch_from_s3(s3_uri)

    if event.get("isBase64Encoded"):
        file_bytes = base64.b64decode(body)
    else:
        file_bytes = body.encode("utf-8") if isinstance(body, str) else body

    if not file_bytes:
        raise ValueError("Empty request body.")

    return file_bytes, content_type
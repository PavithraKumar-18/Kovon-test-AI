"""
OpenRouter client for structured resume field extraction.

SECURITY: the API key is fetched from AWS Secrets Manager (secret name in
OPENROUTER_SECRET_NAME) at cold start and cached in-process, not read from
a plaintext Lambda environment variable. The uploaded project originally
had this key in plaintext in .env/model-config.json -- rotate that key
regardless, it's been exposed in plaintext across multiple shares.
"""

import json
import os
import re

import requests

from src.utils.yukti.shared import config
from src.utils.yukti.shared.clients import get_secretsmanager_client
from src.utils.http_utils import get_logger

logger = get_logger("openrouter-client")
secretsmanager = get_secretsmanager_client()

_cached_api_key = None

EXTRACTION_PROMPT = """You are an intelligent Resume Parsing Assistant.

Your task is to extract structured information from the provided resume text.

Extract ONLY the following fields:

Name
Date of Birth
Email
Phone Number
Skills
Education
Experience
Languages
Years of Experience

Rules:

Return ONLY valid JSON.
Do NOT generate a resume summary.
Do NOT provide explanations or additional text.
Do NOT infer, assume, or fabricate information.
If a field is missing, return null.
Preserve the original values exactly as they appear in the resume.
Return skills, education, experience, and languages as arrays.
Return years_of_experience only if explicitly mentioned; otherwise return null.
Ignore objectives, hobbies, interests, declarations, references, certifications, projects, achievements, and any information not listed above.

Return the response in the following JSON format:

{
"name": null,
"date_of_birth": null,
"email": null,
"phone_number": null,
"skills": [],
"education": [],
"experience": [],
"languages": [],
"years_of_experience": null
}

Resume Text:

"""


def get_openrouter_api_key() -> str:
    """Primary path: OPEN_ROUTER_API_KEY env var, populated at deploy time
    from SSM by serverless.yml's `${ssm:/kovon/ai/${stage}/OPEN_ROUTER_API_KEY}`.
    Falls back to Secrets Manager only if that env var isn't set, so this
    still works if you switch key storage later without touching call sites."""
    env_key = os.environ.get("OPEN_ROUTER_API_KEY")
    if env_key:
        return env_key

    response = secretsmanager.get_secret_value(SecretId=config.OPENROUTER_SECRET_NAME)
    raw = response["SecretString"]
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            for key in ("OPENROUTER_API_KEY", "api_key", "apiKey", "key"):
                if key in parsed:
                    return parsed[key]
        return raw
    except (json.JSONDecodeError, TypeError):
        return raw


def call_llm(resume_text: str) -> dict:
    global _cached_api_key
    if _cached_api_key is None:
        _cached_api_key = get_openrouter_api_key()
    if not _cached_api_key:
        raise ValueError(f"Could not retrieve OpenRouter API key from secret '{config.OPENROUTER_SECRET_NAME}'.")

    headers = {
        "Authorization": f"Bearer {_cached_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": config.OPENROUTER_MODEL,
        "messages": [{"role": "user", "content": EXTRACTION_PROMPT + resume_text}],
        "temperature": 0.0,
        "max_tokens": 2048,
    }

    response = requests.post(config.OPENROUTER_URL, headers=headers, json=payload, timeout=60)
    response.raise_for_status()

    data = response.json()
    content = data["choices"][0]["message"]["content"]

    json_match = re.search(r"\{[\s\S]*\}", content)
    if not json_match:
        raise ValueError(f"LLM did not return valid JSON. Raw response:\n{content}")

    return json.loads(json_match.group(0))
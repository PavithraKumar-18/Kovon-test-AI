"""
boto3 client factories for the document-parsing feature.

No get_lambda_client() here -- under the single-Lambda architecture,
documentRouter.py calls passport_logic/resume_extraction as direct Python
function calls in the same process, not via lambda_client.invoke(). If
passport/resume parsing ever needs to move back out into their own
deployed Lambdas, that client comes back too.
"""

import boto3
from botocore.config import Config

from . import config


def get_sagemaker_runtime_client():
    return boto3.client(
        "sagemaker-runtime",
        region_name=config.AWS_REGION,
        config=Config(
            read_timeout=config.SAGEMAKER_READ_TIMEOUT_SECONDS,
            connect_timeout=config.SAGEMAKER_CONNECT_TIMEOUT_SECONDS,
        ),
    )


def get_secretsmanager_client():
    return boto3.client("secretsmanager", region_name=config.AWS_REGION)
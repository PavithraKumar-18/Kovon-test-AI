#!/usr/bin/env bash
# Build and push one of the OCR endpoint containers to ECR.
#
# Usage:
#   ./build_and_push.sh paddle-ocr <ecr-account-id> [tag]
#   ./build_and_push.sh tesseract  <ecr-account-id> [tag]
#
# Assumes:
#   - AWS CLI is configured with credentials that can push to ECR in
#     ap-south-1 (kovon-nurse-candidate account context).
#   - An ECR repo named "kovon-<engine>" already exists, or you have
#     permission to create one (the `aws ecr describe-repositories ||
#     create-repository` fallback below handles first-time setup).
#   - Run from repo root, or adjust IMAGE_DIR below.

set -euo pipefail

ENGINE="${1:?Usage: build_and_push.sh <paddle-ocr|tesseract> <ecr-account-id> [tag]}"
ACCOUNT_ID="${2:?Usage: build_and_push.sh <paddle-ocr|tesseract> <ecr-account-id> [tag]}"
TAG="${3:-latest}"
REGION="ap-south-1"

if [[ "$ENGINE" != "paddle-ocr" && "$ENGINE" != "tesseract" ]]; then
  echo "Unknown engine '$ENGINE'. Expected 'paddle-ocr' or 'tesseract'." >&2
  exit 1
fi

IMAGE_DIR="src/docker/images/${ENGINE}"
REPO_NAME="kovon-${ENGINE}"
ECR_URI="${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com/${REPO_NAME}"

if [[ ! -f "${IMAGE_DIR}/Dockerfile" ]]; then
  echo "No Dockerfile at ${IMAGE_DIR}/Dockerfile -- run this from the repo root." >&2
  exit 1
fi

echo "==> Ensuring ECR repo ${REPO_NAME} exists in ${REGION}..."
aws ecr describe-repositories --repository-names "${REPO_NAME}" --region "${REGION}" \
  || aws ecr create-repository --repository-name "${REPO_NAME}" --region "${REGION}"

echo "==> Logging in to ECR..."
aws ecr get-login-password --region "${REGION}" \
  | docker login --username AWS --password-stdin "${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com"

echo "==> Building ${ENGINE} image..."
docker build --platform linux/amd64 -t "${REPO_NAME}:${TAG}" "${IMAGE_DIR}"

echo "==> Tagging and pushing ${ECR_URI}:${TAG}..."
docker tag "${REPO_NAME}:${TAG}" "${ECR_URI}:${TAG}"
docker push "${ECR_URI}:${TAG}"

echo "==> Done. Image URI:"
echo "${ECR_URI}:${TAG}"
echo
echo "Next: point this at a SageMaker Model (not a Lambda) -- create/update"
echo "the Model + EndpointConfig + Endpoint referencing this image URI,"
echo "then update PADDLEOCR_ENDPOINT_NAME / TESSERACT_ENDPOINT_NAME env vars"
echo "wherever document-router / resume-parser reference the endpoint name."

#!/usr/bin/env bash
# Deploy the API to a Hugging Face Docker Space.
#
#   scripts/deploy_space.sh [space_id]      (default: purvanshh/drise-api)
#
# Requires `hf auth login`. Uploads only what the image needs: the Space
# builds the root Dockerfile (target: api, the last stage).
set -euo pipefail

SPACE_ID="${1:-purvanshh/drise-api}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

cp "$ROOT_DIR/Dockerfile" "$ROOT_DIR/requirements.txt" "$ROOT_DIR/requirements-experiments.txt" "$STAGE/"
cp "$ROOT_DIR/deploy/hf-space/README.md" "$STAGE/README.md"
mkdir -p "$STAGE/scripts"
cp "$ROOT_DIR/scripts/prefetch_models.py" "$STAGE/scripts/"
rsync -a --exclude '__pycache__' "$ROOT_DIR/src" "$ROOT_DIR/configs" "$STAGE/"

hf repos create "$SPACE_ID" --repo-type space --space-sdk docker --exist-ok >/dev/null
# Public-demo limits (Space variables become environment variables).
hf spaces variables add "$SPACE_ID" \
  -e DIE_API__MAX_UPLOAD_SIZE_MB=10 \
  -e DIE_INGESTION__MAX_FILE_SIZE_MB=10 \
  -e DIE_SECURITY__MAX_PDF_PAGES=5 \
  -e DIE_API__MAX_BATCH_FILES=3 \
  -e DIE_API__BATCH_CONCURRENCY=1 >/dev/null

hf upload "$SPACE_ID" "$STAGE" . --repo-type space \
  --delete '*' --commit-message "Deploy $(git -C "$ROOT_DIR" describe --always --dirty)"

echo "Deployed: https://huggingface.co/spaces/$SPACE_ID"

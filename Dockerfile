# syntax=docker/dockerfile:1.7
#
# Targets:
#   api          (default) FastAPI service, used by docker-compose and the HF Space
#   experiments  benchmark runner: docker build --target experiments .

FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/cache/huggingface \
    PADDLE_PDX_CACHE_HOME=/opt/cache/paddlex \
    PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True \
    MPLCONFIGDIR=/tmp/matplotlib

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only torch first: the default Linux wheel bundles ~2 GB of CUDA libraries.
COPY requirements.txt .
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt


FROM base AS experiments
COPY requirements-experiments.txt .
RUN pip install -r requirements-experiments.txt
COPY . .
CMD ["python", "run_experiments.py"]


FROM base AS api

ARG MODEL_ID=purvanshh/drise-layoutlmv3-cord-funsd
ARG MODEL_REVISION=main
ENV DIE_MODEL__LAYOUTLMV3_MODEL_NAME=${MODEL_ID} \
    DIE_MODEL__REVISION=${MODEL_REVISION} \
    HF_HUB_OFFLINE=1 \
    PORT=7860

COPY scripts/prefetch_models.py /tmp/prefetch_models.py
RUN HF_HUB_OFFLINE=0 python /tmp/prefetch_models.py && rm /tmp/prefetch_models.py

COPY src ./src
COPY configs ./configs

# Hugging Face Spaces run the container as uid 1000.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p data/processed experiments/runs experiments/artifacts data/raw data/annotations \
    && chown -R app:app /app /opt/cache
USER app

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"

CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]

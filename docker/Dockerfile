# SciEGQA CPU-only Docker image
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/root/.cache/huggingface \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    PYTHONPATH=/workspace/src:/workspace/src/sciegqa

WORKDIR /workspace

# Basic system utilities and certificates
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first
RUN python -m pip install --upgrade pip && \
    python -m pip install \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.15.0

# Install the remaining project dependencies
COPY docker/requirements-docker.txt .
RUN python -m pip install -r requirements-docker.txt

# Default container command
CMD ["bash"]

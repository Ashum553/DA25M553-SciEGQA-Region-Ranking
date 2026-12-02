# SciEGQA — CPU Docker Setup

This folder contains the Docker configuration for running SciEGQA in a CPU-only environment.

## Requirements
- Docker Desktop
- Docker Compose
- Hugging Face model cache (optional)

## Build the image

Run from the repository root:

    docker compose -f docker/docker-compose.yml build

## Run interactively

    docker compose -f docker/docker-compose.yml run --rm sciegqa

## Run a pipeline script

Replace SCRIPT_NAME with the actual Python script filename:

    docker compose -f docker/docker-compose.yml run --rm sciegqa python src/sciegqa/SCRIPT_NAME.py

## Notes
- Uses CPU-only PyTorch.
- Mounts the project root at /workspace.
- Mounts the local Hugging Face cache at /root/.cache/huggingface.
- Dataset and model files are not included in the Docker image.
- The .dockerignore file in the repository root excludes large and local files from the build context.

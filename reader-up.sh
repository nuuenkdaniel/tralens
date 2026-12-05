#!/usr/bin/env bash
# Run from the Compose project directory so local .env and overrides apply.
set -euo pipefail
assets=$(cd "$(dirname "$0")" && pwd)
base=$(docker compose config --images reader)
environment=$(docker compose config --environment)
setting() { sed -n "s/^$1=//p" <<< "$environment"; }
device=$(setting TRALENS_OCR_DEVICE)
device=${device:-auto}
if [[ $device != auto && $device != cpu && ! $device =~ ^gpu:(0|[1-9][0-9]*)$ ]]; then
    echo "TRALENS_OCR_DEVICE must be auto, cpu, or gpu:N." >&2
    exit 1
fi

start_cpu() { docker compose up -d --wait --wait-timeout 180 --pull never reader; }
fallback() {
    echo "$1" >&2
    if [[ $device != auto ]]; then exit 1; fi
    echo "Starting the CPU reader." >&2
    TRALENS_OCR_DEVICE=cpu start_cpu
    exit
}
if ! docker image inspect "$base" >/dev/null 2>&1; then
    docker compose pull reader
fi
if [[ $device == cpu ]]; then
    start_cpu
    exit
fi
# An unconditional Compose GPU reservation prevents CPU-only hosts from even
# creating the reader. Ask the daemon before adding that reservation.
gpu_args=(--device nvidia.com/gpu=all)
override_gpu=compose.gpu-cdi.yml
gpu_visible() {
    docker run --rm --pull never --network none "${gpu_args[@]}" --entrypoint /bin/sh "$base" -c 'test -c /dev/nvidiactl' >/dev/null 2>&1
}
if ! gpu_visible; then
    gpu_args=(--gpus all)
    override_gpu=compose.gpu.yml
    if ! gpu_visible; then
        fallback "Docker did not expose an NVIDIA GPU. GPU containers require the NVIDIA Container Toolkit."
    fi
fi

id=$(docker image inspect --format '{{.Id}}' "$base")
export TRALENS_GPU_IMAGE="tralens:ocr-gpu-${id#sha256:}"
docker build --build-arg "TRALENS_BASE_IMAGE=$base" -t "$TRALENS_GPU_IMAGE" - < "$assets/deploy/Dockerfile.ocr-gpu"

target=$device
if [[ $target == auto ]]; then target=gpu:0; fi
if ! docker run --rm --pull never --network none --read-only --tmpfs /tmp "${gpu_args[@]}" --entrypoint python \
    "$TRALENS_GPU_IMAGE" -c 'import sys; sys.path.insert(0,"/app/backend/src"); from tralens.ocr.device import reader_device; reader_device(sys.argv[1])' "$target"; then
    fallback "Paddle could not execute on $target in the CUDA image."
fi

# Retain the project's other overrides, including operator-supplied model mounts.
files=$(setting COMPOSE_FILE)
sep=$(setting COMPOSE_PATH_SEPARATOR)
sep=${sep:-:}
if [[ -z $files ]]; then
    files=compose.yml
    for override in compose.override.yaml compose.override.yml; do
        if [[ -f $override ]]; then files+="$sep$override"; break; fi
    done
fi
COMPOSE_FILE="$files$sep$assets/$override_gpu" docker compose up -d --wait --wait-timeout 180 --pull never reader

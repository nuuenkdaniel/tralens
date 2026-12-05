#!/usr/bin/env bash
# Run from the Compose project directory so local .env and overrides apply.
set -euo pipefail
assets=$(cd "$(dirname "$0")" && pwd)
pull=false
if [[ $# == 1 && $1 == --pull ]]; then
    pull=true
elif [[ $# != 0 ]]; then
    echo "Usage: $0 [--pull]" >&2
    exit 2
fi
base=$(docker compose config --images reader)
environment=$(docker compose config --environment)
setting() { sed -n "s/^$1=//p" <<< "$environment"; }
device=$(setting TRALENS_OCR_DEVICE)
device=${device:-auto}
if [[ $device != auto && $device != cpu && ! $device =~ ^gpu:(0|[1-9][0-9]*)$ ]]; then
    echo "TRALENS_OCR_DEVICE must be auto, cpu, or gpu:N." >&2
    exit 1
fi

up=(up -d --wait --wait-timeout 180 --pull never reader)
start_cpu() {
    if $pull || ! docker image inspect "$base" >/dev/null 2>&1; then docker compose pull reader; fi
    TRALENS_OCR_DEVICE=cpu docker compose "${up[@]}"
}
fallback() {
    echo "$1" >&2
    if [[ $device != auto ]]; then exit 1; fi
    echo "Starting the CPU reader." >&2
    start_cpu
    exit
}
if [[ $device == cpu ]]; then start_cpu; exit; fi

gpu_args=(--device nvidia.com/gpu=all)
override_gpu=compose.gpu-cdi.yml
# New engines advertise CDI devices directly. Older engines need a probe.
devices=$(docker info --format '{{range .DiscoveredDevices}}{{println .ID}}{{end}}' 2>/dev/null || true)
if ! grep -Fxq 'nvidia.com/gpu=all' <<< "$devices"; then
    if ! docker image inspect "$base" >/dev/null 2>&1; then docker compose pull reader; fi
    gpu_visible() {
        docker run --rm --pull never --network none "${gpu_args[@]}" --entrypoint /bin/sh "$base" -c 'test -c /dev/nvidiactl' >/dev/null 2>&1
    }
    if ! gpu_visible; then
        gpu_args=(--gpus all)
        override_gpu=compose.gpu.yml
        if ! gpu_visible; then fallback "Docker did not expose an NVIDIA GPU."; fi
    fi
fi

gpu=$(setting TRALENS_GPU_IMAGE)
if [[ -z $gpu ]]; then
    if [[ $base == *@* ]]; then fallback "Set TRALENS_GPU_IMAGE to the matching GPU digest for $base."; fi
    if [[ ${base##*/} == *:* ]]; then gpu="$base-gpu"; else gpu="$base:latest-gpu"; fi
fi
export TRALENS_GPU_IMAGE="$gpu"
# Retain operator-supplied mounts and overrides on both device paths.
files=$(setting COMPOSE_FILE)
sep=$(setting COMPOSE_PATH_SEPARATOR)
sep=${sep:-:}
if [[ -z $files ]]; then
    files=compose.yml
    for override in compose.override.yaml compose.override.yml; do
        if [[ -f $override ]]; then files+="$sep$override"; break; fi
    done
fi
gpu_compose() { COMPOSE_FILE="$files$sep$assets/$override_gpu" docker compose "$@"; }
if $pull || ! docker image inspect "$gpu" >/dev/null 2>&1; then gpu_compose pull reader; fi
target=$device
if [[ $target == auto ]]; then target=gpu:0; fi
if ! docker run --rm --pull never --network none --read-only --tmpfs /tmp "${gpu_args[@]}" --entrypoint python \
    "$gpu" -c 'import sys; sys.path.insert(0,"/app/backend/src"); from tralens.ocr.device import reader_device; reader_device(sys.argv[1])' "$target"; then
    fallback "Paddle could not execute on $target in the CUDA image."
fi
gpu_compose "${up[@]}"

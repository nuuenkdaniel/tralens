#!/usr/bin/env bash
set -euo pipefail

source_dir=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
cp "$source_dir/compose.yml" "$work/"
cd "$work"
export COMPOSE_FILE="$work/compose.yml" COMPOSE_PROJECT_NAME="tralens-smoke-${RANDOM}${RANDOM}"

cleanup() {
    docker compose logs --no-color reader || true
    docker compose down || true
    rm -rf "$work"
}
trap cleanup EXIT

export TRALENS_UID="$(id -u)" TRALENS_GID="$(id -g)"
export TRALENS_FRONTIER_PROVIDER=disabled
export TRALENS_PORT="${TRALENS_SMOKE_PORT:-7871}"
export TRALENS_LIBRARY="$work/tralens-data/library"
export TRALENS_CONFIG="$work/tralens-data/config"
export TRALENS_STATE="$work/tralens-data/state"
export TRALENS_MODELS="$work/tralens-data/models"
export TRALENS_ASSETS="$work/tralens-data/assets"
unset COMPOSE_PROFILES TRALENS_ORIGIN TRALENS_FONTS TRALENS_OLLAMA TRALENS_OCR_ROOT
install -d -m 700 tralens-data/{library,config,state,models,assets}

export TRALENS_REGISTRATION=open
"$source_dir/reader-up.sh"
curl -fsS "http://127.0.0.1:$TRALENS_PORT/healthz"
docker compose exec -T reader python - < "$source_dir/tests/compose_smoke.py"
export TRALENS_ORIGIN=https://tralens.example
"$source_dir/reader-up.sh"
docker compose exec -T reader python - < "$source_dir/tests/compose_smoke.py" | tee smoke-result.json

docker compose down
tar -cf backup.tar tralens-data
mv tralens-data original-data
tar -xf backup.tar
export TRALENS_REGISTRATION=closed
"$source_dir/reader-up.sh"
job=$(python3 -c 'import json; print(json.load(open("smoke-result.json"))["job"])')
docker compose exec -T reader python - "$job" < "$source_dir/tests/compose_smoke.py"

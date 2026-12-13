#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
module load Python/3.12.3-GCCcore-13.3.0
TASK_ENV=$(mktemp -d "${TMPDIR:-/tmp}/imagenette-build-XXXXXX")
trap 'rm -rf "$TASK_ENV"' EXIT
export UV_CACHE_DIR="$TASK_ENV/cache"
export UV_PROJECT_ENVIRONMENT="$TASK_ENV/env"
export UV_PYTHON_DOWNLOADS=never
export UV_LINK_MODE=copy
if [ -f uv.lock ]; then
    .tools/uv/uv sync --locked --python "$(command -v python3)"
else
    .tools/uv/uv sync --python "$(command -v python3)"
fi
tar -C "$TASK_ENV/env" -czf .tools/eda-env.tar.gz.new .
mv .tools/eda-env.tar.gz.new .tools/eda-env.tar.gz
